# Variant-effect prediction

This command implements GENERator's bidirectional scoring protocol, with a
**48-bp readout by default**. It supports SNVs, insertions, deletions and
multi-base substitutions represented by nonempty reference and alternative
DNA alleles.

For each variant, it constructs a left-context forward input and a
right-context reverse-complement input. Each direction uses the same prompt
for both alleles. The default readout spans eight complete 6-mer tokens:

```text
score_forward = log P(REF readout | left prompt)
              - log P(ALT readout | left prompt)
score_reverse = log P(RC REF readout | RC right prompt)
              - log P(RC ALT readout | RC right prompt)
score = (score_forward + score_reverse) / 2
```

Positive scores favor the reference allele. These are sequence-compatibility
scores, not calibrated clinical probabilities. Both directions together use
four allele-specific inputs per variant.

## Inputs and execution

Install the repository's requirements with Python 3.10. Provide a CSV, CSV.gz
or Parquet variant table and an assembly-matched FASTA. The script creates its
`.fai` index if one is not present:

```bash
python src/tasks/downstream/variant_effect_prediction.py \
  --input /path/to/variants.csv \
  --fasta /path/to/GRCh38.fa --assembly GRCh38 \
  --model GenerTeam/GENERator-eukaryote-1.2b-base \
  --prompt-bp 49152 --readout-bp 48 \
  --output-dir ./vep_results
```

Required variant fields are `chrom`, `position`, `ref` and `alt`. Positions are
**1-based**. Alleles must be distinct, nonempty A/C/G/T strings, including the
anchor base for a VCF-style insertion or deletion. Split multiallelic records
and convert symbolic alleles to explicit DNA sequences before scoring.

Supply `variant_id` to retain your own unique row identifiers. Other metadata
columns are retained. If `label` is supplied, use `0` for benign and `1` for
pathogenic; it is used only to calculate evaluation metrics. The reference
assembly defaults to `GRCh38`; set `--assembly` for another assembly. The aliases
`hg38`/`GRCh38` and `hg19`/`GRCh37` are normalized. If the input has an `assembly`
column, every row must match the declared assembly.

FASTA contig names should match `chrom`. An exact match is preferred; a `chr`
prefix is added or removed only when needed to find an existing contig. Any
such mapping is recorded in the output metadata. The entire REF allele is
checked against the reference before model loading.

The default model is `GenerTeam/GENERator-eukaryote-1.2b-base`. `--model` also
accepts another compatible GENERator checkpoint or a local checkpoint
directory. The default prompt is 49,152 bp, corresponding to 8,192 canonical
DNA tokens. Adding the default readout and one unscored BOS gives **8,201 total
tokens**. Checkpoint token limits include the prompt, readout and BOS.

Both lengths are **DNA bases**, not tokens. `--prompt-bp` is the requested
maximum context: the script uses the available reference near a chromosome
boundary, removes leading `N` bases in the scoring orientation, and trims only
the distant end to complete 6-mers. For example, a requested 8,192-bp prompt
uses at most 8,190 bp. If the model token limit requires a shorter prompt, the
distant end is shortened further while preserving the allele and readout.
A variant with no available prompt can still use the BOS token.

`--readout-bp` accepts a positive requested width; a nonmultiple of six is
rounded **up** to cover the requested region, for example 50 to 54 bp. The
default 48-bp width gives eight scored tokens. Other widths such as 6, 24 or
96 bp are available for comparison. Requested and effective readout lengths
are recorded in `metadata.json`; actual context lengths are recorded for each
variant and direction. Scores from different widths should be compared with
their settings recorded.

## Use the paper's inputs

The [Source Data and Reproduction dataset](https://huggingface.co/datasets/GenerTeam/GENERator_Source_Data_and_Reproduction)
contains individual variant records, saved scores and analysis workflows.
After extracting its archive, for example:

```bash
python src/tasks/downstream/variant_effect_prediction.py \
  --input /path/to/GENERator_Source_Data/data/source_data/vep/A_clinvar_by_type.csv.gz \
  --fasta /path/to/GRCh38.fa --assembly GRCh38 \
  --output-dir ./vep_results_clinvar_by_type
```

The ClinVar tasks use GRCh38; the BRCA saturation-mutagenesis tasks use GRCh37.
Reference FASTA files and model weights are supplied separately.

## Precision, devices and preparation checks

Inference defaults to BF16 (`--dtype bfloat16`). Regional logits are converted
to FP32 before log-softmax and summation. Other explicit precision choices are
`float16` and `float32`. For a CPU smoke test:

```bash
python src/tasks/downstream/variant_effect_prediction.py \
  --input /path/to/variants.csv --fasta /path/to/GRCh38.fa \
  --device cpu --dtype float32 --limit 2 \
  --output-dir ./vep_results_cpu
```

The default device setting uses all visible CUDA GPUs, or CPU if none are
available. `--device cuda:0` selects one GPU. `--batch-size` counts **allele
inputs per GPU**, not variants; its default of four can hold the two alleles
in both directions for one variant. Choose the batch size according to prompt
length and available memory.

To validate reference alleles and construct both windows without downloading
or loading a model:

```bash
python src/tasks/downstream/variant_effect_prediction.py \
  --input /path/to/variants.csv --fasta /path/to/GRCh38.fa \
  --prepare-only --limit 10 \
  --output-dir ./vep_prepared
```

Preparation does not validate the checkpoint tokenizer or produce scores.
The continuation begins after the **full REF allele**, including bases beyond
the selected readout for long alleles. Reverse scoring reverse-complements the
**full allele before clipping** to the readout. Both allele inputs have equal
length. Prompt and readout are tokenized separately to preserve their boundary.

## Outputs and missing results

Each run writes a new output directory containing:

- `predictions.csv`: original metadata, `variant_id`, `score_forward`,
  `score_reverse`, their mean `score`, `context_bp_forward`,
  `context_bp_reverse`, directional statuses and missing reasons.
- `metadata.json`: input and execution settings, numerical precision and
  processing counts.
- `metrics.json`: AUROC and AUPRC when scored examples from both classes are
  available. AUPRC is **average precision**. Missing scores are excluded, and
  the number of evaluated and omitted rows is reported. Metrics pool all scored
  variants with binary labels; they are not the unweighted means across strata
  used for the paper's Figure 3A–D Overall values. The published reproduction
  package provides those stratified benchmark analyses.

Input order is preserved. An output directory may be new or empty; existing
results are not overwritten. If an input already contains a score or another
reserved output field, its
previous value is retained under an `input_` prefix.

A reference mismatch aborts the run. A shortened context is handled
automatically. A readout that cannot be completed at the reference boundary,
or contains ambiguous bases, is recorded as a missing prediction. Internal
ambiguity in the prompt is retained. If either direction is unavailable, the final
bilateral score remains blank, with a reason; no partial-direction substitute
or imputed value is used. Preparation-only rows are marked `prepared_only`
and have blank scores. Invalid tokenization, a model limit too small for the
BOS plus readout, and model/runtime errors abort explicitly.

## Tests

```bash
python -m unittest discover -s tests -p test_variant_effect_prediction.py -v
```

The tests use explicit insertion/deletion examples, configurable readout
widths, full-allele reverse complements, invalid-reference controls, tiny
randomly initialized LLaMA models and temporary CSV/Parquet/FASTA inputs.
They check likelihood indexing, batched execution, metrics, preparation-only
runs and actual CPU inference without downloading weights. They do not
establish the accuracy of a trained checkpoint.
