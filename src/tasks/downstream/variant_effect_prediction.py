"""Score variants by averaging forward and right-RC regional likelihood ratios.

Run from the repository root; see docs/variant_effect_prediction.md for geometry,
input formats, precision and output definitions.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import platform
import threading

import pandas as pd
from tqdm.auto import tqdm

if __package__:
    from .vep_protocol import DNA, InputError, READOUT_BP, build_window, encode_window, score_batch
else:
    from vep_protocol import DNA, InputError, READOUT_BP, build_window, encode_window, score_batch

RESULT_COLUMNS = (
    "score_forward", "score_reverse", "score", "status_forward", "status_reverse",
    "status", "missing_reason_forward", "missing_reason_reverse", "context_bp_forward", "context_bp_reverse",
)
MISSING_WINDOW_ERRORS = {
    "incomplete_reference_window", "ambiguous_readout", "invalid_reference_alphabet",
}


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Variants in CSV, CSV.gz or parquet format")
    parser.add_argument("--fasta", required=True, help="Reference FASTA (creates its index if needed)")
    parser.add_argument("--assembly", default="GRCh38", help="Declared assembly of the supplied reference")
    parser.add_argument("--model", default="GenerTeam/GENERator-eukaryote-1.2b-base")
    parser.add_argument("--prompt-bp", type=int, default=49152,
                        help="Maximum prompt DNA bases, excluding readout/BOS; automatically shortened as needed (default: 49152)")
    parser.add_argument("--readout-bp", type=int, default=READOUT_BP,
                        help="Scored region in bp; rounded up to complete 6-mers (default: 48)")
    parser.add_argument("--batch-size", type=int, default=4, help="Allele sequences per inference batch per device")
    parser.add_argument("--device", default="auto", help="auto: all available CUDA GPUs, otherwise CPU; or cpu/cuda:N")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--output-dir", default="./vep_results", help="New directory for CSV predictions and JSON metadata/metrics")
    parser.add_argument("--prepare-only", action="store_true", help="Validate variants and windows without loading a model")
    parser.add_argument("--limit", type=int, help="Explicit smoke test: process only the first N input rows")
    args = parser.parse_args(argv)
    if args.prompt_bp < 0 or args.readout_bp < 1:
        parser.error("--prompt-bp must be nonnegative and --readout-bp must be positive")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")
    args.readout_bp_requested = args.readout_bp
    args.readout_bp = ((args.readout_bp + 5) // 6) * 6
    if args.readout_bp != args.readout_bp_requested:
        print(f"Using a {args.readout_bp}-bp readout to cover {args.readout_bp_requested} requested bases with complete 6-mers.", flush=True)
    args.assembly = normalize_assembly(args.assembly)
    return args


def normalize_assembly(value):
    value = str(value).strip()
    return {"hg38": "GRCh38", "grch38": "GRCh38", "hg19": "GRCh37", "grch37": "GRCh37"}.get(value.lower(), value)


def _position(value):
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number < 1 or number != number.to_integral_value():
            raise ValueError
        return int(number)
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f"Variant position must be a positive one-based integer: {value!r}") from exc


def load_rows(path, assembly, limit=None):
    frame = (pd.read_parquet(path) if str(path).endswith(".parquet") else
             pd.read_csv(path, dtype=str, keep_default_na=False))
    required = {"chrom", "ref", "alt"}
    if not required.issubset(frame.columns) or not {"position", "pos"}.intersection(frame.columns):
        raise ValueError("Input requires chrom, position (or pos), ref and alt columns")
    total = len(frame)
    if total == 0:
        raise ValueError("Input contains no variants")
    if limit is not None:
        frame = frame.iloc[:limit].copy()
    # Keep pre-existing predictions as explicitly named input metadata.
    renamed = {}
    for column in RESULT_COLUMNS:
        if column in frame.columns:
            name = "input_" + column
            while name in frame.columns or name in renamed.values():
                name = "input_" + name
            renamed[column] = name
    frame = frame.rename(columns=renamed).astype(object)
    frame = frame.where(pd.notna(frame), "")
    rows = frame.to_dict("records")
    for row in rows:
        position = _position(row.get("position", row.get("pos")))
        if "pos" in row and _position(row["pos"]) != position:
            raise ValueError("position and pos disagree")
        row["position"] = position
        row["chrom"] = str(row["chrom"]).strip()
        row["ref"], row["alt"] = str(row["ref"]).upper(), str(row["alt"]).upper()
        if (not row["ref"] or not row["alt"] or row["ref"] == row["alt"]
                or set(row["ref"] + row["alt"]) - DNA):
            raise ValueError("REF/ALT must be distinct, nonempty ACGT strings; split multiallelic records first")
        if "assembly" in row and row["assembly"] and normalize_assembly(row["assembly"]) != assembly:
            raise ValueError(f"Input assembly {row['assembly']!r} differs from declared reference {assembly!r}")
        row["assembly"] = assembly
        if "variant_id" not in row:
            row["variant_id"] = f"{assembly}:{row['chrom']}:{position}:{row['ref']}:{row['alt']}"
        row["variant_id"] = str(row["variant_id"])
    ids = [r["variant_id"] for r in rows]
    if any(not value.strip() for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("variant_id must be nonempty and unique; supply distinct IDs for intentional replicate rows")
    return rows, total, renamed


class Reference:
    """Load one shared reference; only unambiguous chr-prefix aliases are accepted."""

    def __init__(self, args):
        self.handle = None
        self.lock = threading.Lock()
        self.aliases = {}
        import pysam
        path = Path(args.fasta)
        if not path.is_file():
            raise ValueError(f"Reference FASTA does not exist: {path}")
        if not Path(str(path) + ".fai").is_file():
            print(f"Indexing reference FASTA: {path}", flush=True)
            pysam.faidx(str(path))
        self.handle = pysam.FastaFile(str(path))
        self.lengths = dict(zip(self.handle.references, self.handle.lengths))

    def resolve(self, chrom):
        if chrom in self.lengths:
            return chrom
        alias = chrom[3:] if chrom.startswith("chr") else "chr" + chrom
        if alias not in self.lengths:
            raise ValueError(f"Contig {chrom!r} is absent from the reference")
        self.aliases[chrom] = alias
        return alias

    def fetch(self, chrom, start, end):
        chrom = self.resolve(chrom)
        start, end = max(0, start), min(end, self.lengths[chrom])
        if start >= end:
            return ""
        with self.lock:
            return self.handle.fetch(chrom, start, end)

    def close(self):
        if self.handle is not None:
            self.handle.close()


def validate_references(rows, reference):
    for row in rows:
        p = row["position"] - 1
        observed = reference.fetch(row["chrom"], p, p + len(row["ref"])).upper()
        if observed != row["ref"]:
            raise ValueError(f"Variant {row['variant_id']}: reference_mismatch: complete REF does not match the declared reference")


def resolve_devices(name):
    import torch
    if name == "auto":
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    device = torch.device(name)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Supported devices are cpu or cuda:N")
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} is unavailable")
        return [f"cuda:{index}"]
    return ["cpu"]


class Backend:
    def __init__(self, args, device):
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.device = device
        if device.startswith("cuda") and args.dtype == "bfloat16":
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError(f"{device} does not support BF16; explicitly select another --dtype")
        config = AutoConfig.from_pretrained(args.model)
        if config.model_type != "llama":
            raise ValueError("This scorer supports GENERator Llama checkpoints with 6-mer tokenization")
        self.token_cap = getattr(config, "max_position_embeddings", None)
        if not isinstance(self.token_cap, int) or self.token_cap < args.readout_bp // 6 + 1:
            raise ValueError("The requested readout and BOS exceed the checkpoint's token capacity; use a shorter --readout-bp")
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.bos_token_id
        # SDPA avoids the quadratic attention matrix of eager attention at 8192 tokens.
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model, config=config, torch_dtype=getattr(torch, args.dtype),
            attn_implementation="sdpa").to(device).eval()
        self.metadata = {
            "device": device, "requested_dtype": args.dtype,
            "parameter_dtypes": sorted({str(p.dtype) for p in self.model.parameters() if p.is_floating_point()}),
            "token_cap": self.token_cap, "checkpoint_commit": getattr(config, "_commit_hash", None),
            "torch": torch.__version__, "transformers": transformers.__version__, "attention": "sdpa",
        }


def score_rows(rows, reference, args, backend):
    results = [{**row, **{k: None for k in RESULT_COLUMNS}} for row in rows]
    pending, keys = [], []
    likelihoods = {}

    def flush():
        if not pending:
            return
        values = score_batch(backend.model, pending, backend.device, backend.pad_id)
        for key, value in zip(keys, values):
            likelihoods[key] = value
        pending.clear()
        keys.clear()

    for index, row in enumerate(tqdm(rows, desc=backend.device if backend else "Preparing", unit="variant")):
        for orientation in ("forward", "reverse"):
            result = results[index]
            try:
                window = build_window(reference.fetch, row["chrom"], row["position"], row["ref"], row["alt"],
                                      args.prompt_bp, orientation, readout_bp=args.readout_bp)
                result["context_bp_" + orientation] = len(window.prompt)
                if backend is None:
                    result["status_" + orientation] = "prepared_only"
                    continue
                prepared = encode_window(window, backend.tokenizer, backend.token_cap)
                result["context_bp_" + orientation] = prepared[0]["prompt_bp_used"]
            except InputError as exc:
                if exc.code not in MISSING_WINDOW_ERRORS:
                    raise ValueError(f"Variant {row['variant_id']}: {exc.code}: {exc}") from exc
                result["status_" + orientation] = "missing"
                result["missing_reason_" + orientation] = exc.code
                continue
            result["status_" + orientation] = "scored"
            for allele, item in zip(("ref", "alt"), prepared):
                pending.append(item)
                keys.append((index, orientation, allele))
                if len(pending) == args.batch_size:
                    flush()
    flush()
    for index, result in enumerate(results):
        for orientation in ("forward", "reverse"):
            if result["status_" + orientation] == "scored":
                result["score_" + orientation] = (likelihoods[index, orientation, "ref"] -
                                                 likelihoods[index, orientation, "alt"])
        forward, reverse = result["score_forward"], result["score_reverse"]
        if forward is not None and reverse is not None:
            result["score"] = (forward + reverse) / 2
            result["status"] = "scored"
        elif all(result["status_" + d] == "prepared_only" for d in ("forward", "reverse")):
            result["status"] = "prepared_only"
        else:
            result["status"] = "missing"
    return results


def evaluate_predictions(results):
    from sklearn.metrics import average_precision_score, roc_auc_score
    pairs = []
    for row in results:
        label = row.get("label", "")
        if label == "" or label is None:
            continue
        try:
            label = float(label)
        except (ValueError, TypeError) as exc:
            raise ValueError("Labels must be binary: 1 pathogenic, 0 benign; omit label for unlabeled scoring") from exc
        if label not in (0, 1):
            raise ValueError("Labels must be 0 or 1; omit label for unlabeled scoring")
        if row["score"] is not None:
            pairs.append((int(label), row["score"]))
    metrics = {"n_total": len(results), "n_scored": sum(r["score"] is not None for r in results),
               "n_evaluated": len(pairs), "n_omitted": len(results) - len(pairs),
               "AUROC": None, "AUPRC": None, "AUPRC_definition": "average_precision_score",
               "aggregation": "pooled across scored variants with binary labels"}
    if len({label for label, _ in pairs}) == 2:
        labels, scores = zip(*pairs)
        metrics.update(AUROC=float(roc_auc_score(labels, scores)),
                       AUPRC=float(average_precision_score(labels, scores)))
    else:
        metrics["reason"] = "No scored binary labels, or only one class is present"
    return metrics


def local_sha256(path):
    if not path or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    args = parse_arguments(argv)
    output = Path(args.output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output destination is not empty: {output}; choose an empty or new directory")
    rows, total_rows, renamed = load_rows(args.input, args.assembly, args.limit)
    # Validate labels before any expensive model work.
    evaluate_predictions([{**r, "score": None} for r in rows])
    reference = Reference(args)
    try:
        validate_references(rows, reference)
        devices = [] if args.prepare_only else resolve_devices(args.device)[:len(rows)]
        backends = [Backend(args, device) for device in devices]
        print(f"Validated {len(rows)} variants; {'preparing windows only' if args.prepare_only else 'scoring on ' + ', '.join(devices)}", flush=True)
        if len(backends) > 1:
            with ThreadPoolExecutor(max_workers=len(backends)) as pool:
                shards = list(pool.map(lambda pair: score_rows(rows[pair[0]::len(backends)], reference, args, pair[1]),
                                       enumerate(backends)))
            by_id = {row["variant_id"]: row for shard in shards for row in shard}
            results = [by_id[row["variant_id"]] for row in rows]
        else:
            results = score_rows(rows, reference, args, backends[0] if backends else None)
        metrics = evaluate_predictions(results)
        metadata = {
            "protocol": "GENERator bilateral regional readout", "format_version": 1,
            "model": args.model, "assembly": args.assembly,
            "input": args.input, "input_sha256": local_sha256(args.input),
            "reference": args.fasta, "contig_aliases": reference.aliases,
            "fasta_index_sha256": local_sha256(args.fasta + ".fai"),
            "rows_in_input": total_rows, "rows_processed": len(rows), "row_order": "input order",
            "renamed_input_columns": renamed, "prompt_bp": args.prompt_bp,
            "context_policy": "clip at contig boundaries, strip leading Ns after orientation, trim distal bases to whole 6-mers and token capacity",
            "prompt_tokens_canonical": args.prompt_bp // 6,
            "readout_bp_requested": args.readout_bp_requested,
            "readout_bp": args.readout_bp, "readout_tokens": args.readout_bp // 6, "BOS_tokens": 1, "predictor_shift": 1,
            "score_definition": "mean(forward REF-ALT, right-RC REF-ALT), summed readout log likelihoods",
            "missing_policy": "empty final score if either direction is missing; no imputation",
            "reference_validation": "full REF equality for every processed row",
            "batch_size_allele_sequences_per_device": args.batch_size,
            "prepare_only": args.prepare_only, "statuses": dict(Counter(r["status"] for r in results)),
            "runtime": [b.metadata for b in backends], "python": platform.python_version(),
        }
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).to_csv(output / "predictions.csv", index=False, mode="x")
        metadata["predictions_sha256"] = local_sha256(output / "predictions.csv")
        for filename, contents in (("metadata.json", metadata), ("metrics.json", metrics)):
            with (output / filename).open("x") as stream:
                stream.write(json.dumps(contents, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"output": str(output), "statuses": metadata["statuses"], "metrics": metrics}, indent=2))
    finally:
        reference.close()


if __name__ == "__main__":
    main()
