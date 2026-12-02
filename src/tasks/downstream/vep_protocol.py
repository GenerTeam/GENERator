"""GENERator's reference-anchored regional scoring, with a default 48-bp readout."""

from dataclasses import dataclass
import inspect
from numbers import Integral


READOUT_BP = 48
DNA = frozenset("ACGT")
IUPAC = frozenset("ACGTRYSWKMBDHVN")
COMPLEMENT = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")


class InputError(ValueError):
    """An invalid variant, unavailable window or invalid numerical readout."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AlleleWindow:
    prompt: str
    ref_readout: str
    alt_readout: str
    orientation: str
    prompt_bp_requested: int = None
    prompt_bp_available: int = None


def reverse_complement(sequence):
    sequence = sequence.upper()
    if set(sequence) - IUPAC:
        raise InputError("invalid_dna", "Sequence contains unsupported DNA symbols")
    return sequence.translate(COMPLEMENT)[::-1]


def _fetch_exact(fetch, chrom, start, end):
    if start < 0 or end < start:
        raise InputError("incomplete_reference_window", "Requested flank extends beyond the reference")
    if start == end:
        return ""
    try:
        sequence = fetch(chrom, start, end).upper()
    except (KeyError, ValueError, IndexError) as exc:
        raise InputError("reference_unavailable", str(exc)) from exc
    if len(sequence) != end - start:
        raise InputError("incomplete_reference_window", "Reference fetch returned a truncated flank")
    if set(sequence) - IUPAC:
        raise InputError("invalid_reference_alphabet", "Reference contains unsupported DNA symbols")
    return sequence


def _fetch_prompt(fetch, chrom, start, end):
    """Allow a prompt to end at the contig boundary, without padding it."""
    if start == end:
        return ""
    try:
        sequence = fetch(chrom, start, end).upper()
    except (KeyError, ValueError, IndexError) as exc:
        raise InputError("reference_unavailable", str(exc)) from exc
    if len(sequence) > end - start:
        raise InputError("invalid_reference_window", "Reference fetch returned an oversized prompt")
    if set(sequence) - IUPAC:
        raise InputError("invalid_reference_alphabet", "Reference contains unsupported DNA symbols")
    return sequence


def _normalize_prompt(prompt):
    """Remove distal Ns and partial 6-mers until neither can expose the other."""
    while prompt:
        trimmed = prompt.lstrip("N")
        trimmed = trimmed[len(trimmed) % 6:]
        if trimmed == prompt:
            return prompt
        prompt = trimmed
    return ""


def build_window(fetch, chrom, position, ref, alt, prompt_bp, orientation, readout_bp=READOUT_BP):
    """Construct equal-length REF/ALT inputs from a one-based variant position.

    ``fetch`` accepts zero-based, half-open reference coordinates. Both alleles
    share the same prompt and continuation outside the complete REF interval.
    The full allele is reverse-complemented before clipping in reverse scoring.
    Prompts may be shortened at chromosome boundaries. Leading N bases and an
    incomplete distal 6-mer are removed after orientation; the allele boundary
    is preserved. The readout stays complete and is never padded or converted
    to a single-base marginalization protocol.
    """
    if orientation not in ("forward", "reverse"):
        raise ValueError("orientation must be forward or reverse")
    if (not isinstance(prompt_bp, Integral) or isinstance(prompt_bp, bool)
            or prompt_bp < 0):
        raise ValueError("prompt_bp must be a nonnegative integer")
    if (not isinstance(readout_bp, Integral) or isinstance(readout_bp, bool)
            or readout_bp < 1 or readout_bp % 6):
        raise ValueError("readout_bp must be a positive multiple of six")
    try:
        position_int = int(position)
    except (ValueError, TypeError, OverflowError) as exc:
        raise InputError("invalid_position", "position must be a one-based integer") from exc
    if isinstance(position, bool) or str(position_int) != str(position) or position_int < 1:
        raise InputError("invalid_position", "position must be a one-based integer")
    if not isinstance(ref, str) or not isinstance(alt, str):
        raise InputError("invalid_allele", "Distinct, nonempty ACGT alleles are required")
    ref, alt = ref.upper(), alt.upper()
    if not ref or not alt or ref == alt or set(ref + alt) - DNA:
        raise InputError("invalid_allele", "Distinct, nonempty ACGT alleles are required")
    p = position_int - 1
    if _fetch_exact(fetch, chrom, p, p + len(ref)) != ref:
        raise InputError("reference_mismatch", "Complete REF does not match the reference genome")

    continuation_bp = max(0, readout_bp - min(len(ref), len(alt)))
    if orientation == "forward":
        prompt = _fetch_prompt(fetch, chrom, max(0, p - prompt_bp), p)
        continuation = _fetch_exact(fetch, chrom, p + len(ref), p + len(ref) + continuation_bp)
        oriented_ref, oriented_alt = ref, alt
    else:
        prompt = reverse_complement(_fetch_prompt(fetch, chrom, p + len(ref), p + len(ref) + prompt_bp))
        continuation = reverse_complement(_fetch_exact(fetch, chrom, p - continuation_bp, p))
        oriented_ref, oriented_alt = reverse_complement(ref), reverse_complement(alt)
    readouts = tuple((allele + continuation)[:readout_bp] for allele in (oriented_ref, oriented_alt))
    if any(len(readout) != readout_bp for readout in readouts):
        raise InputError("incomplete_reference_window", "Both readouts must have the requested length")
    if any(set(readout) - DNA for readout in readouts):
        raise InputError("ambiguous_readout", "The local readout must contain only ACGT")
    available_bp = len(prompt)
    prompt = _normalize_prompt(prompt)
    return AlleleWindow(prompt, readouts[0], readouts[1], orientation, int(prompt_bp), available_bp)


def encode_window(window, tokenizer, token_cap):
    """Tokenize prompt and readout separately, with one unscored BOS token."""
    if not isinstance(token_cap, Integral) or isinstance(token_cap, bool) or token_cap < 1:
        raise ValueError("token_cap must be a positive integer")
    bos = tokenizer.bos_token_id
    if not isinstance(bos, Integral) or isinstance(bos, bool) or bos < 0:
        raise ValueError("The tokenizer must provide a valid BOS token ID")
    if len(window.prompt) % 6 or set(window.prompt) - IUPAC:
        raise InputError("invalid_prompt", "Prompt must be IUPAC DNA with length divisible by six")
    readout_bp = len(window.ref_readout)
    if not readout_bp or readout_bp % 6 or len(window.alt_readout) != readout_bp:
        raise InputError("readout_tokenization", "REF and ALT readouts must have the same positive length divisible by six")
    count = readout_bp // 6
    if token_cap < count + 1:
        raise InputError("token_capacity", "The model token limit cannot fit BOS and the complete readout")
    vocabulary = tokenizer.get_vocab()
    encoded_readouts = []
    for readout in (window.ref_readout, window.alt_readout):
        if set(readout) - DNA:
            raise InputError("ambiguous_readout", "Each readout must contain only canonical DNA bases")
        expected = [vocabulary.get(readout[i:i + 6]) for i in range(0, readout_bp, 6)]
        readout_ids = list(tokenizer(readout, add_special_tokens=False)["input_ids"])
        if any(value is None for value in expected) or len(readout_ids) != count or readout_ids != expected:
            raise InputError("readout_tokenization", "Readout must encode as complete 6-mer tokens")
        encoded_readouts.append(readout_ids)
    # GENERator uses non-overlapping 6-mers. Remove the excess distal chunks
    # together, then check actual tokenization before constructing either allele.
    max_prompt_tokens = token_cap - count - 1
    prompt = _normalize_prompt(window.prompt[max(0, len(window.prompt) - max_prompt_tokens * 6):])
    while True:
        prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"]) if prompt else []
        if len(prompt_ids) <= max_prompt_tokens:
            break
        if not prompt:
            raise InputError("token_capacity", "The model token limit cannot fit BOS and the complete readout")
        prompt = _normalize_prompt(prompt[6:])
    prepared = []
    for readout_ids in encoded_readouts:
        ids = [int(bos)] + prompt_ids + readout_ids
        if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 0 for value in ids):
            raise InputError("invalid_tokenization", "Tokenizer returned invalid token IDs")
        prepared.append({
            "ids": [int(value) for value in ids], "start": 1 + len(prompt_ids), "count": count,
            "prompt_bp_used": len(prompt),
            "prompt_bp_available": window.prompt_bp_available if window.prompt_bp_available is not None else len(window.prompt),
            "prompt_bp_requested": window.prompt_bp_requested if window.prompt_bp_requested is not None else len(window.prompt),
        })
    return tuple(prepared)


def score_batch(model, prepared, device, pad_token_id):
    """Return each allele's summed readout log likelihood, using causal shift 1.

    Inputs are right-padded with an attention mask. Native Llama versions can
    restrict their language-model head to the final required positions. Only
    the readout logits rows are converted to FP32 and reduced. All entries in
    one batch must use the same readout width.
    """
    import torch

    if not prepared:
        return []
    if not isinstance(pad_token_id, Integral) or isinstance(pad_token_id, bool) or pad_token_id < 0:
        raise ValueError("pad_token_id must be a nonnegative integer")
    count = prepared[0]["count"]
    if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
        raise ValueError("Prepared readout count must be a positive integer")
    for item in prepared:
        if item["count"] != count or item["start"] < 1 or item["start"] + count > len(item["ids"]):
            raise ValueError("Prepared alleles must have valid readout intervals of the same width")
    width = max(len(item["ids"]) for item in prepared)
    ids = torch.full((len(prepared), width), int(pad_token_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(ids)
    for row, item in enumerate(prepared):
        length = len(item["ids"])
        ids[row, :length] = torch.tensor(item["ids"], dtype=torch.long, device=device)
        attention_mask[row, :length] = 1
    starts = torch.tensor([item["start"] for item in prepared], dtype=torch.long, device=device)
    positions = starts[:, None] + torch.arange(count, device=device)[None, :]
    row_indices = torch.arange(len(prepared), device=device)[:, None]
    # Transformers 4.49 and newer versions use different names for this
    # optimization. A shared suffix must include the shortest padded row's
    # first readout predictor as well as every longer row's readout.
    forward_parameters = inspect.signature(model.forward).parameters
    keep = width - min(item["start"] for item in prepared) + 1
    head_options = {}
    if "logits_to_keep" in forward_parameters:
        head_options["logits_to_keep"] = keep
    elif "num_logits_to_keep" in forward_parameters:
        head_options["num_logits_to_keep"] = keep
    model.eval()
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=attention_mask, use_cache=False, **head_options).logits
        offset = width - logits.shape[1]
        predictor_positions = positions - 1 - offset
        if offset < 0 or bool((predictor_positions < 0).any()):
            raise ValueError("Model output does not contain the required causal predictor positions")
        regional_logits = logits[row_indices, predictor_positions].float()
        if not bool(torch.isfinite(regional_logits).all()):
            raise InputError("nonfinite_logits", "Regional logits contain nonfinite values")
        targets = ids[row_indices, positions]
        values = torch.log_softmax(regional_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(-1)
        if not bool(torch.isfinite(values).all()):
            raise InputError("nonfinite_score", "Regional log likelihood is not finite")
    return values.cpu().tolist()
