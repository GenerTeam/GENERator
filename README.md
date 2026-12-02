<p align="center">
  <picture>
    <img alt="Gener" src="figures/logo.png" width=50%>
  </picture>
</p>

<h1 align="center">GENERator: A Long-Context Generative Genomic Foundation Model</h1>

## ⚠️ Important Notice
If you are using GENERator for **sequence generation**, please ensure that the length of each input sequence is a multiple of **6**. This can be achieved by either:  
1. Padding the sequence on the left with `'A'` (**left padding**);  
2. Truncating the sequence from the left (**left truncation**).  

This requirement arises because GENERator employs a **6-mer** tokenizer. If the input sequence length is not a multiple of **6**, the tokenizer will append an `'<oov>'` (out-of-vocabulary) token to the end of the token sequence. This can result in uninformative subsequent generations, such as repeated `'AAAAAA'`.  

We apologize for any inconvenience this may cause and recommend adhering to the above guidelines to ensure accurate and meaningful generation results.

## 📰 News
* 🤗 **[2026-07-06]** Important update to `GENERator-prokaryote-1.2b-base`,
  `GENERator-prokaryote-3b-base`, please re-download the [weights](https://huggingface.co/GenerTeam/GENERator-v2-prokaryote-1.2b-base) for optimal performance.
* 📑 **[2026-01-31]** GENERator-v2 technical report is now available on [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.01.27.702015v1)!
* 🤗 **[2025-11-05]** GENERator-v2 series are now available on [HuggingFace](https://huggingface.co/GenerTeam/)!
* 📑 **[2025-02-12]** Our paper is now available on [arXiv](https://arxiv.org/abs/2502.07272)!
* 🤗 **[2025-02-11]** Our models `GENERator-eukaryote-1.2b-base`,
  `GENERator-eukaryote-3b-base` are now available on [HuggingFace](https://huggingface.co/GenerTeam/)!

## 🔭 Overview

<div align="center">
  <img src="figures/sequence_recovery_eukaryote.png" />
  <img src="figures/sequence_recovery_prokaryote.png" />
  <img src="figures/clinvar.png" />
  <img src="figures/generation_time.png" width="60%" />
  <img src="figures/embedding.png" width="60%" />
</div>

In this repository, we present GENERator, a collection of generative genomic foundation models utilizing the transformer
decoder architecture, trained on expansive DNA datasets derived from
the [RefSeq database](https://www.ncbi.nlm.nih.gov/refseq/). Our evaluations demonstrate that the GENERator consistently
achieves state-of-the-art performance across a wide spectrum of benchmarks,
including [Genomic Benchmarks](https://huggingface.co/datasets/katielink/genomic-benchmarks/tree/main), [NT tasks](https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised),
and our newly proposed [Gener tasks](https://huggingface.co/GenerTeam).

Beyond benchmark performance, the GENERator adheres to the central dogma of molecular biology, accurately generating
protein-coding DNA sequences that produce proteins structurally analogous to known families. Moreover, the GENERator
showcases significant promise in sequence optimization, particularly in the design of enhancer sequences that regulate
gene expression during various biological stages, highlighting its potential for a series of biologically significant
tasks. Our findings position the GENERator as a vital resource for genomic research and biotechnological advancement. By
enhancing our capability to interpret and predict genomic sequences, the GENERator paves the way for profound
improvements in our understanding of complex biological systems and the development of precise genomic interventions.

For more technical details, please refer to our paper on [arXiv](https://arxiv.org/abs/2502.07272).

In this repository, you will find the following model checkpoints:

| Model Name                          | Parameters | Data  |          Category          |                                    Status                                     |
|-------------------------------------|:----------:|:-----:|:--------------------------:|:-----------------------------------------------------------------------------:|
| `GENERator-eukaryote-1.2b-base`     |    1.2B    | 386B  |         Eukaryote          |[Available](https://huggingface.co/GenerTeam/GENERator-eukaryote-1.2b-base)    |
| `GENERator-eukaryote-3b-base`       |     3B     | 386B  |         Eukaryote          |[Available](https://huggingface.co/GenerTeam/GENERator-eukaryote-3b-base)      |
| `GENERator-v2-eukaryote-1.2b-base`  |    1.2B    | 422B  |         Eukaryote          |[Available](https://huggingface.co/GenerTeam/GENERator-v2-eukaryote-1.2b-base) |
| `GENERator-v2-eukaryote-3b-base`    |     3B     | 422B  |         Eukaryote          |[Available](https://huggingface.co/GenerTeam/GENERator-v2-eukaryote-3b-base)   |
| `GENERator-v2-prokaryote-1.2b-base` |    1.2B    | 515B  |         Prokaryote         |[Available](https://huggingface.co/GenerTeam/GENERator-v2-prokaryote-1.2b-base)|
| `GENERator-v2-prokaryote-3b-base`   |     3B     | 515B  |         Prokaryote         |[Available](https://huggingface.co/GenerTeam/GENERator-v2-prokaryote-3b-base)  |

## 📈 Benchmark Performance

![benchmark](figures/benchmarks.png)

## 🎯 Quick Start

### Dependencies

* Clone this repo, cd into it

```shell
git clone https://github.com/GenerTeam/GENERator.git
cd GENERator
```

* Install requirements with Python 3.10

```shell
pip install -r requirements.txt
```

* To support much longer sequence lengths during pre‐training, we recommend installing both [Liger Kernel]( https://github.com/linkedin/Liger-Kernel) and [FlashAttention](https://github.com/Dao-AILab/flash-attention). Remarkably, using sliding‐window attention on just one A100 GPU, we extended the base‐pair (bp) context length to 1 million.
```shell
pip install liger-kernel
pip install flash-attn --no-build-isolation
```

> If your network cannot access huggingface.co normally, we recommend using the following mirror:
> ```shell
> export HF_ENDPOINT=https://hf-mirror.com
> ```

### Downstream

#### Variant Effect Prediction

The revised protocol scores a **48-bp readout** for each allele using both
**left-context forward** and **right-context reverse-complement** inputs, then
averages the two REF-minus-ALT log-likelihood differences. It supports SNVs,
insertions, deletions and multi-base substitutions. The default checkpoint is
`GenerTeam/GENERator-eukaryote-1.2b-base`, with a 49,152-bp prompt and BF16
inference.

```shell
python src/tasks/downstream/variant_effect_prediction.py \
  --input /path/to/variants.csv \
  --fasta /path/to/GRCh38.fa --assembly GRCh38 \
  --output-dir ./vep_results
```

`--prompt-bp` and `--readout-bp` specify **DNA bases**, not tokens. The script
automatically adapts the available context to chromosome boundaries and 6-mer
tokenization, and records the actual lengths used. The default
`--readout-bp 48` implements the paper's protocol. See the
[VEP guide](docs/variant_effect_prediction.md) for input formats, alternative
readout widths, CPU and preparation-only runs, precision and score interpretation. The paper's source data and reproduction workflows
are available in the [Source Data and Reproduction dataset](https://huggingface.co/datasets/GenerTeam/GENERator_Source_Data_and_Reproduction).

#### Sequence Recovery

This task (previously called Next Kmer Prediction) evaluates the model ability to recover DNA sequences.

To run sequence recovery on our [datasets](https://huggingface.co/datasets/GenerTeam/sequence-recovery), you can use the
following command:

```shell
# FP32 (default)
python src/tasks/downstream/sequence_recovery.py

# BF16 for faster inference (recommended if supported)
python src/tasks/downstream/sequence_recovery.py --bf16
```
Note: BF16 provides faster inference with minimal accuracy impact on supported hardware.

#### Sequence Understanding (Classification/Regression)

To run the sequence understanding task
on [Gener Tasks](https://huggingface.co/datasets/GenerTeam/gener-tasks), [NT Tasks](https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks_revised), [Genomic Benchmarks](https://huggingface.co/katarinagresova), [DeepSTARR Enhancer](https://huggingface.co/datasets/GenerTeam/DeepSTARR-enhancer-activity),
you can use the following arguments:

* Gener Tasks
    * `--dataset_name GenerTeam/gener-tasks`
    * `--subset_name gene_classification` or `--subset_name taxonomic_classification`
* NT Tasks
    * `--dataset_name InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`
    * `--subset_name H2AFZ` or `--subset_name H3K27ac` or ...
* Genomic Benchmarks
    * `--dataset_name katarinagresova/Genomic_Benchmarks_demo_human_or_worm` or
      `--dataset_name katarinagresova/Genomic_Benchmarks_human_ocr_ensembl` or ...
* DeepSTARR Enhancer Activity
    * `--dataset_name GenerTeam/DeepSTARR-enhancer-activity`
    * `--problem_type regression`

on following command:

```shell
# Using single GPU
python src/tasks/downstream/sequence_understanding.py \
    --model_name GenerTeam/GENERator-v2-eukaryote-1.2b-base \
    --dataset_name ${DATASET_NAME} \
    --subset_name ${SUBSET_NAME} \
    --batch_size ${BATCH_SIZE} \
    --problem_type ${PROBLEM_TYPE} \
    --main_metrics ${MAIN_METRICS}

# Using multiple GPUs on single node (DDP)
torchrun --nnodes=1 \
    --nproc_per_node=${NUM_GPUS} \
    --rdzv_backend=c10d \
    src/tasks/downstream/sequence_understanding.py \
    --dataset_name ${DATASET_NAME}

# Using multiple GPUs on multiple nodes (DDP)
torchrun --nnodes=${NUM_NODES} \
    --nproc_per_node=${NUM_GPUS_PER_NODE} \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    src/tasks/downstream/sequence_understanding.py \
    --dataset_name ${DATASET_NAME}

# Using DeepSpeed or Full Sharded Data Parallel (FSDP)
torchrun --nnodes=${NUM_NODES} \
    --nproc_per_node=${NUM_GPUS_PER_NODE} \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    src/tasks/downstream/sequence_understanding.py \
    --distributed_type deepspeed \ # or fsdp
    --dataset_name ${DATASET_NAME}
```

#### Causal Language Modeling Fine-tuning

To fine-tune a GENERator base model for DNA sequence generation (e.g., [DeepSTARR Enhancer](https://huggingface.co/datasets/GenerTeam/DeepSTARR-enhancer-activity), [Histone coding DNA sequence (CDS)](https://huggingface.co/datasets/GenerTeam/histone-cds), [Cytochrome P450 CDS](https://huggingface.co/datasets/GenerTeam/cytochrome-p450-cds)),
you can use the following arguments:

Data input (choose exactly one):

* HuggingFace datasets
    * DeepSTARR Enhancer Activity: `--dataset_name GenerTeam/DeepSTARR-enhancer-activity`
    * Histone CDS: `--dataset_name GenerTeam/histone-cds`
    * Cytochrome P450 CDS: `--dataset_name GenerTeam/cytochrome-p450-cds`
    * Optional: `--subset_name ${SUBSET_NAME}`, `--dataset_split train` (default), `--sequence_col sequence` (default).
* Local parquet
    * `--parquet_path ${PARQUET_PATH}` (file or directory of parquet files)
    * Optional: `--sequence_col sequence` (default).

on following command:

```shell
# Using single GPU
python src/tasks/downstream/fine_tuning.py \
    --model_name GenerTeam/GENERator-eukaryote-1.2b-base \
    --dataset_name ${DATASET_NAME} \
    --epochs ${NUM_EPOCHS} \
    --batch_size ${BATCH_SIZE}

# Using multiple GPUs on single node
torchrun --nnodes=1 \
    --nproc_per_node=${NUM_GPUS} \
    --rdzv_backend=c10d \
    src/tasks/downstream/fine_tuning.py \
    --distributed_type fsdp \ # or deepspeed/ddp
    --dataset_name ${DATASET_NAME}

# Using multiple GPUs on multiple nodes
torchrun --nnodes=${NUM_NODES} \
    --nproc_per_node=${NUM_GPUS_PER_NODE} \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    src/tasks/downstream/fine_tuning.py \
    --distributed_type fsdp \ # or deepspeed/ddp
    --dataset_name ${DATASET_NAME}
```
Note: Replace `--dataset_name ${DATASET_NAME}` with `--parquet_path ${PARQUET_PATH}` for local parquet.

## 📚 Datasets

* [Eukaryotic Gener Tasks](https://huggingface.co/datasets/GenerTeam/gener-tasks)
* [Prokaryotic Gener Tasks](https://huggingface.co/datasets/GenerTeam/prokaryotic-gener-tasks)
* [Sequence Recovery](https://huggingface.co/datasets/GenerTeam/sequence-recovery)

## 📜 Citation

```
@article {li2026generator2,
	author = {Li, Qiuyi and Zhan, Zhihao and Feng, Shikun and Zhu, Yiheng and He, Yuan and Wu, Wei and Shi, Zhenghang and Wang, Shengjie and Hu, Zongyong and Yang, Zhao and Li, Jiaoyang and Tang, Jian and Liu, Haiguang and Qin, Tao},
	title = {GENERator-v2: Reconciling Coarse Tokenization with Single-Nucleotide Resolution in Genomic Language Modeling},
	elocation-id = {2026.01.27.702015},
	year = {2026},
	doi = {10.64898/2026.01.27.702015},
	publisher = {Cold Spring Harbor Laboratory},
	URL = {https://www.biorxiv.org/content/early/2026/05/04/2026.01.27.702015},
	journal = {bioRxiv}
}

@article{wu2025generator,
  title={GENERator: a long-context generative genomic foundation model},
  author={Wu, Wei and Li, Qiuyi and Li, Mingyang and Fu, Kun and Feng, Fuli and Ye, Jieping and Xiong, Hui and Wang, Zheng},
  journal={arXiv preprint arXiv:2502.07272},
  year={2025}
}
```
