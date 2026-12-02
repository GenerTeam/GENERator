"""Independent geometry, likelihood and public-CLI checks without model downloads."""
from pathlib import Path
import csv
import itertools
import json
import math
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/tasks/downstream"))
from vep_protocol import AlleleWindow, InputError, build_window, encode_window, score_batch


class SixmerTokenizer:
    bos_token_id = 4096
    pad_token_id = 4097

    def __init__(self):
        self.vocab = {"".join(chars): index for index, chars in enumerate(itertools.product("ACGT", repeat=6))}

    def get_vocab(self):
        return self.vocab

    def __call__(self, sequence, add_special_tokens=False):
        if add_special_tokens or len(sequence) % 6:
            raise AssertionError("Expected segmented DNA with special tokens disabled")
        return {"input_ids": [self.vocab[sequence[i:i + 6]] for i in range(0, len(sequence), 6)]}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.genome = "A" * 120 + "ACGTAC" + "GATTAC" * 40

    def fetch(self, chrom, start, end):
        if chrom != "1" or start < 0:
            raise ValueError("Reference interval unavailable")
        return self.genome[start:min(end, len(self.genome))]

    def build(self, ref, alt, orientation="forward", position=121, prompt_bp=60, readout_bp=48):
        return build_window(self.fetch, "1", position, ref, alt, prompt_bp, orientation, readout_bp=readout_bp)

    def test_forward_insertion_and_deletion_use_the_full_ref_boundary(self):
        insertion = self.build("A", "ATGC")
        self.assertEqual(insertion.prompt, "A" * 60)
        self.assertEqual(insertion.ref_readout, "ACGTAC" + "GATTAC" * 7)
        self.assertEqual(insertion.alt_readout, ("ATGC" + "CGTAC" + "GATTAC" * 8)[:48])
        deletion = self.build("ACGTAC", "A")
        self.assertEqual(deletion.ref_readout, "ACGTAC" + "GATTAC" * 7)
        self.assertEqual(deletion.alt_readout, "A" + ("GATTAC" * 8)[:47])

    def test_reverse_prompt_starts_after_complete_ref(self):
        window = self.build("ACGTAC", "A", "reverse")
        self.assertEqual(window.prompt, "GTAATC" * 10)
        self.assertEqual(window.ref_readout, "GTACGT" + "T" * 42)
        self.assertEqual(window.alt_readout, "T" * 48)

    def test_configurable_readout_widths_preserve_indel_boundaries(self):
        for width in (6, 12, 24, 48, 96):
            with self.subTest(readout_bp=width):
                forward = self.build("ACGTAC", "A", readout_bp=width)
                reverse = self.build("ACGTAC", "A", "reverse", readout_bp=width)
                self.assertEqual(forward.ref_readout, ("ACGTAC" + "GATTAC" * 20)[:width])
                self.assertEqual(forward.alt_readout, ("A" + "GATTAC" * 20)[:width])
                self.assertEqual(reverse.ref_readout, ("GTACGT" + "T" * 96)[:width])
                self.assertEqual(reverse.alt_readout, "T" * width)
                self.assertEqual(len(forward.prompt), 60)
        for width in (0, 1, 7, -6, True):
            with self.subTest(readout_bp=width), self.assertRaises(ValueError):
                self.build("A", "C", readout_bp=width)

    def test_long_alleles_are_reverse_complemented_before_clipping(self):
        self.genome = "A" * 120 + "A" * 50 + "C" * 30 + "G" * 120
        window = self.build("A" * 50 + "C" * 30, "A" * 80 + "C" * 80, "reverse")
        self.assertEqual(window.prompt, "C" * 60)
        self.assertEqual(window.ref_readout, "G" * 30 + "T" * 18)
        self.assertEqual(window.alt_readout, "G" * 48)

    def test_complete_ref_is_checked_beyond_the_local_readout(self):
        ref = self.genome[120:220]
        bad_ref = ref[:-1] + ("A" if ref[-1] != "A" else "C")
        with self.assertRaises(InputError) as caught:
            self.build(bad_ref, "C")
        self.assertEqual(caught.exception.code, "reference_mismatch")

    def test_boundary_prompt_uses_available_context_but_readout_stays_complete(self):
        near_start = self.build("A", "C", position=7)
        self.assertEqual(near_start.prompt, "A" * 6)
        self.assertEqual(len(near_start.ref_readout), 48)
        near_end_position = len(self.genome) - 53
        ref = self.genome[near_end_position - 1]
        near_end = self.build(ref, "A" if ref != "A" else "C", "reverse", position=near_end_position)
        self.assertEqual(len(near_end.prompt), 48)
        self.assertEqual(len(near_end.ref_readout), 48)
        with self.assertRaises(InputError) as caught:
            self.build("C", "A", position=len(self.genome))
        self.assertIn(caught.exception.code, ("incomplete_reference_window", "reference_unavailable"))

    def test_leading_ns_and_partial_distal_kmers_are_trimmed(self):
        self.genome = self.genome[:60] + "N" * 5 + self.genome[65:]
        window = self.build("A", "C")
        self.assertEqual(window.prompt, "A" * 54)
        self.assertEqual(window.ref_readout, "ACGTAC" + "GATTAC" * 7)
        self.assertEqual(self.build("A", "C", prompt_bp=59).prompt, "A" * 54)
        self.assertEqual(self.build("A", "C", position=1).prompt, "")

    def test_phase_trimming_also_removes_newly_exposed_leading_ns(self):
        self.genome = self.genome[:107] + "A" + "N" * 6 + "C" * 6 + self.genome[120:]
        window = self.build("A", "C", prompt_bp=13)
        self.assertEqual(window.prompt, "C" * 6)

    def test_readout_ambiguity_is_missing_but_prompt_ambiguity_is_preserved(self):
        self.genome = self.genome[:65] + "N" + self.genome[66:]
        self.assertIn("N", self.build("A", "C").prompt)
        self.genome = self.genome[:132] + "N" + self.genome[133:]
        with self.assertRaises(InputError) as caught:
            self.build("A", "C")
        self.assertEqual(caught.exception.code, "ambiguous_readout")

    def test_invalid_prompt_and_position_are_rejected(self):
        self.assertEqual(self.build("A", "C", prompt_bp=0).prompt, "")
        self.assertEqual(self.build("A", "C", prompt_bp=59).prompt, "A" * 54)
        self.assertEqual(self.build("A", "C", prompt_bp=8192).prompt, "A" * 120)
        for prompt in (-6, True):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                self.build("A", "C", prompt_bp=prompt)
        for position in (0, -1, 1.5, "01", True):
            with self.subTest(position=position), self.assertRaises(InputError) as caught:
                self.build("A", "C", position=position)
            self.assertEqual(caught.exception.code, "invalid_position")


class LikelihoodTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SixmerTokenizer()

    def test_one_unscored_bos_and_exactly_eight_readout_tokens(self):
        window = AlleleWindow("A" * 60, "C" * 48, "G" * 48, "forward")
        ref, alt = encode_window(window, self.tokenizer, 19)
        for item, base in ((ref, "C"), (alt, "G")):
            expected = {
                "ids": [4096] + [self.tokenizer.vocab["AAAAAA"]] * 10 + [self.tokenizer.vocab[base * 6]] * 8,
                "start": 11, "count": 8,
            }
            self.assertEqual({key: item[key] for key in expected}, expected)
            self.assertEqual(item["prompt_bp_used"], 60)
        trimmed, _ = encode_window(window, self.tokenizer, 18)
        self.assertEqual(trimmed["start"], 10)
        self.assertEqual(trimmed["prompt_bp_used"], 54)
        bos_only, _ = encode_window(window, self.tokenizer, 9)
        self.assertEqual(bos_only["start"], 1)
        self.assertEqual(bos_only["prompt_bp_used"], 0)
        with self.assertRaises(InputError) as caught:
            encode_window(window, self.tokenizer, 8)
        self.assertEqual(caught.exception.code, "token_capacity")

    def test_wrong_readout_token_ids_are_rejected(self):
        class WrongTokenizer(SixmerTokenizer):
            def __call__(self, sequence, add_special_tokens=False):
                return {"input_ids": [0] * (len(sequence) // 6)}
        window = AlleleWindow("A" * 60, "C" * 48, "G" * 48, "forward")
        with self.assertRaises(InputError) as caught:
            encode_window(window, WrongTokenizer(), 64)
        self.assertEqual(caught.exception.code, "readout_tokenization")

    def test_configurable_readout_token_counts(self):
        for width in (6, 12, 24, 48, 96):
            with self.subTest(readout_bp=width):
                window = AlleleWindow("A" * 60, "C" * width, "G" * width, "forward")
                ref, alt = encode_window(window, self.tokenizer, 64)
                self.assertEqual(ref["start"], 11)
                self.assertEqual(ref["count"], width // 6)
                self.assertEqual(len(ref["ids"]), 11 + width // 6)
                self.assertEqual(alt["count"], ref["count"])

    def test_capacity_trimming_also_removes_newly_exposed_leading_ns(self):
        window = AlleleWindow("A" * 6 + "N" * 60, "C" * 48, "G" * 48, "forward")
        ref, alt = encode_window(window, self.tokenizer, 19)
        self.assertEqual(ref["prompt_bp_used"], 0)
        self.assertEqual(alt["prompt_bp_used"], 0)
        self.assertEqual(ref["start"], 1)
        self.assertEqual(len(ref["ids"]), 9)

    def test_shift_one_and_fp32_log_softmax(self):
        import torch
        logits = (torch.arange(84, dtype=torch.float32).reshape(12, 7) / 9).to(torch.bfloat16)
        logits[3, 1] += 3
        class FixedModel(torch.nn.Module):
            def forward(self, input_ids, attention_mask, use_cache):
                return SimpleNamespace(logits=logits.unsqueeze(0))
        ids = [0, 1, 2, 3, 1, 5, 4, 2, 6, 1, 3, 0]
        expected = sum(float(torch.log_softmax(logits[i - 1].float(), dim=-1)[ids[i]]) for i in range(4, 12))
        observed = score_batch(FixedModel(), [{"ids": ids, "start": 4, "count": 8}], "cpu", 0)
        self.assertAlmostEqual(observed[0], expected, places=5)

    def test_real_tiny_llama_batched_likelihood_matches_independent_forwards(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(13)
        config = LlamaConfig(vocab_size=4098, max_position_embeddings=64, hidden_size=16,
                             intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=2, attention_dropout=0, bos_token_id=4096,
                             pad_token_id=4097)
        model = LlamaForCausalLM(config).eval()
        prepared = []
        for prompt, direction in (("ACGTAC", "forward"), ("GATTAC" * 10, "reverse")):
            prepared.extend(encode_window(AlleleWindow(prompt, "C" * 48, "G" * 48, direction), self.tokenizer, 64))
        expected = []
        with torch.inference_mode():
            for item in prepared:
                ids = torch.tensor([item["ids"]])
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0]
                total = sum(float(torch.log_softmax(logits[i - 1].float(), -1)[ids[0, i]])
                            for i in range(item["start"], item["start"] + 8))
                expected.append(total)
        observed = score_batch(model, prepared, "cpu", self.tokenizer.pad_token_id)
        self.assertEqual(len(observed), 4)
        for value, target in zip(observed, expected):
            self.assertTrue(math.isfinite(value))
            self.assertAlmostEqual(value, target, places=4)


class CLIPreparationTests(unittest.TestCase):
    def setUp(self):
        import pysam
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.genome = "ACGT" * 100
        self.fasta = self.folder / "reference.fa"
        self.fasta.write_text(">1\n" + self.genome + "\n")
        pysam.faidx(str(self.fasta))
        self.input = self.folder / "variants.csv"
        self.rows = [
            {"variant_id": "z", "assembly": "GRCh38", "chrom": "1", "position": 121, "ref": "A", "alt": "ACG", "label": 1},
            {"variant_id": "a", "assembly": "GRCh38", "chrom": "1", "position": 201, "ref": "ACG", "alt": "A", "label": 0},
        ]
        with self.input.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0])
            writer.writeheader()
            writer.writerows(self.rows)

    def run_cli(self, *arguments):
        command = [sys.executable, str(ROOT / "src/tasks/downstream/variant_effect_prediction.py"),
                   "--prepare-only", "--device", "cpu", "--prompt-bp", "60",
                   "--model", str(self.folder / "no-model-download"), *map(str, arguments)]
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)

    def read_prepared(self, folder):
        with (folder / "predictions.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["status"] == "prepared_only" for row in rows))
        self.assertTrue(all(row["score"] == "" for row in rows))
        self.assertTrue(all(row["score_forward"] == row["score_reverse"] == "" for row in rows))
        self.assertIsInstance(json.loads((folder / "metadata.json").read_text()), dict)
        self.assertIsInstance(json.loads((folder / "metrics.json").read_text()), dict)
        return rows

    def test_csv_and_indexed_fasta_prepare_without_checkpoint(self):
        output = self.folder / "prepared"
        output.mkdir()
        Path(str(self.fasta) + ".fai").unlink()
        result = self.run_cli("--input", self.input, "--fasta", self.fasta, "--output-dir", output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(Path(str(self.fasta) + ".fai").is_file())
        rows = self.read_prepared(output)
        self.assertEqual([r["variant_id"] for r in rows], ["z", "a"])
        before = (output / "predictions.csv").read_bytes()
        repeat = self.run_cli("--input", self.input, "--fasta", self.fasta, "--output-dir", output)
        self.assertNotEqual(repeat.returncode, 0)
        self.assertEqual((output / "predictions.csv").read_bytes(), before)

    def test_variant_parquet_and_indexed_fasta_prepare_without_checkpoint(self):
        import pandas as pd
        variants = self.folder / "variants.parquet"
        pd.DataFrame(self.rows).to_parquet(variants)
        output = self.folder / "parquet_prepared"
        result = self.run_cli("--input", variants, "--fasta", self.fasta, "--output-dir", output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.read_prepared(output)
        self.assertEqual([r["variant_id"] for r in rows], ["z", "a"])

    def test_ref_mismatch_aborts_before_model_loading(self):
        self.input.write_text(self.input.read_text().replace("121,A,ACG", "121,C,ACG"))
        output = self.folder / "invalid"
        result = self.run_cli("--input", self.input, "--fasta", self.fasta, "--output-dir", output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("reference", (result.stdout + result.stderr).lower())
        self.assertFalse((output / "predictions.csv").exists())

    def test_missing_direction_has_no_bilateral_score(self):
        self.input.write_text("variant_id,chrom,position,ref,alt\nedge,1,7,G,A\n")
        output = self.folder / "one_direction_missing"
        result = self.run_cli("--input", self.input, "--fasta", self.fasta, "--output-dir", output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with (output / "predictions.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["status_forward"], "prepared_only")
        self.assertEqual(row["status_reverse"], "missing")
        self.assertEqual(row["status"], "missing")
        self.assertEqual(row["score"], "")
        self.assertEqual(row["context_bp_forward"], "6")
        self.assertTrue(row["missing_reason_reverse"])

    def test_cli_rounds_readout_up_and_records_requested_width(self):
        output = self.folder / "rounded_width"
        result = self.run_cli("--input", self.input, "--fasta", self.fasta,
                              "--readout-bp", 50, "--output-dir", output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        metadata = json.loads((output / "metadata.json").read_text())
        self.assertEqual(metadata["readout_bp_requested"], 50)
        self.assertEqual(metadata["readout_bp"], 54)
        self.read_prepared(output)

    def test_actual_inference_with_saved_tiny_llama_and_sixmer_tokenizer(self):
        import torch
        from tokenizers import Tokenizer, Regex
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Split
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        tokenizer = SixmerTokenizer()
        vocab = {**tokenizer.vocab, "<s>": 4096, "<pad>": 4097, "<unk>": 4098}
        raw_tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        raw_tokenizer.pre_tokenizer = Split(Regex("[ACGT]{6}"), behavior="isolated")
        fast = PreTrainedTokenizerFast(tokenizer_object=raw_tokenizer,
                                      bos_token="<s>", pad_token="<pad>", unk_token="<unk>")
        checkpoint = self.folder / "tiny_checkpoint"
        fast.save_pretrained(checkpoint)
        torch.manual_seed(29)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=4099, max_position_embeddings=64,
            hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=2, attention_dropout=0, bos_token_id=4096, pad_token_id=4097)).eval()
        model.save_pretrained(checkpoint)
        # Preserve an input score rather than letting it replace the new output.
        with self.input.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*self.rows[0], "score"])
            writer.writeheader()
            writer.writerows({**row, "score": 99} for row in self.rows)
        output = self.folder / "actual_scores"
        result = subprocess.run([
            sys.executable, str(ROOT / "src/tasks/downstream/variant_effect_prediction.py"),
            "--input", str(self.input), "--fasta", str(self.fasta), "--model", str(checkpoint),
            "--device", "cpu", "--dtype", "float32", "--prompt-bp", "60",
            "--readout-bp", "24", "--batch-size", "3", "--output-dir", str(output),
        ], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with (output / "predictions.csv").open(newline="") as stream:
            observed = list(csv.DictReader(stream))
        self.assertEqual([row["variant_id"] for row in observed], ["z", "a"])
        for source, row in zip(self.rows, observed):
            direction_scores = []
            for direction in ("forward", "reverse"):
                window = build_window(lambda chrom, start, end: self.genome[start:end],
                                      "1", source["position"], source["ref"], source["alt"], 60,
                                      direction, readout_bp=24)
                allele_scores = []
                for item in encode_window(window, tokenizer, 64):
                    ids = torch.tensor([item["ids"]])
                    with torch.inference_mode():
                        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0]
                    allele_scores.append(sum(float(torch.log_softmax(logits[i - 1].float(), -1)[ids[0, i]])
                                             for i in range(item["start"], item["start"] + 4)))
                expected = allele_scores[0] - allele_scores[1]
                direction_scores.append(expected)
                self.assertAlmostEqual(float(row["score_" + direction]), expected, places=4)
                self.assertEqual(row["status_" + direction], "scored")
            self.assertAlmostEqual(float(row["score"]), sum(direction_scores) / 2, places=4)
            self.assertEqual(row["input_score"], "99")
        metadata = json.loads((output / "metadata.json").read_text())
        self.assertEqual(metadata["readout_bp"], 24)
        self.assertEqual(metadata["readout_tokens"], 4)
        self.assertEqual(metadata["runtime"][0]["requested_dtype"], "float32")


class MetricsTests(unittest.TestCase):
    def test_average_precision_and_missing_score_exclusion(self):
        from variant_effect_prediction import evaluate_predictions
        rows = [{"label": 1, "score": .1}, {"label": 0, "score": .8},
                {"label": 1, "score": .6}, {"label": 1, "score": None}]
        metrics = evaluate_predictions(rows)
        # Positive ranks are 2 and 3: AP = (1/2 + 2/3)/2 = 7/12.
        self.assertAlmostEqual(metrics["AUPRC"], 7 / 12)
        self.assertEqual(metrics["n_evaluated"], 3)
        self.assertEqual(metrics["n_omitted"], 1)
        self.assertEqual(metrics["AUPRC_definition"], "average_precision_score")


if __name__ == "__main__":
    unittest.main()
