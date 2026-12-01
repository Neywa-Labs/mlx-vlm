# Granite Embedding Vision R2 retrieval accuracy

Measured on 2026-12-01 with the implementation in this port, Apple M5 Max (128 GiB).

## Scope

Complete test splits of three predefined ViDoRe v1 subsets: **1,225 distinct queries and 1,070 candidate pages**. Retrieval is exhaustive within each dataset. These results are not the full ten-dataset ViDoRe v1 average or the eight-benchmark model-card average.

| Dataset | Original rows | Distinct queries | Candidate pages | Pinned revision |
|---|---:|---:|---:|---|
| [docvqa](https://huggingface.co/datasets/vidore/docvqa_test_subsampled) | 500 | 451 | 500 | [`49bf8f13`](https://huggingface.co/datasets/vidore/docvqa_test_subsampled/tree/49bf8f13e13c41dd8cdb0cae5314e31c1da1e0d6) |
| [infovqa](https://huggingface.co/datasets/vidore/infovqa_test_subsampled) | 500 | 494 | 500 | [`f793e830`](https://huggingface.co/datasets/vidore/infovqa_test_subsampled/tree/f793e830aaeae1ceb8a2df626fc555b3fd04d3db) |
| [tabfquad](https://huggingface.co/datasets/vidore/tabfquad_test_subsampled) | 280 | 280 | 70 | [`16c8e633`](https://huggingface.co/datasets/vidore/tabfquad_test_subsampled/tree/16c8e633612fbda7400bfcbbc31d61a7534f580f) |

## Aggregate results

Unweighted mean across the three datasets. All metrics are on a 0–1 scale; higher is better.

| Model | Multi-vector nDCG@5 | Single-vector nDCG@5 | Multi-vector Recall@1 | Single-vector Recall@1 |
|---|---:|---:|---:|---:|
| Upstream PyTorch FP32 (MPS) | 0.816881 | 0.714069 | 0.762823 | 0.634830 |
| MLX BF16 | 0.817757 | 0.716016 | 0.764301 | 0.636983 |
| MLX 8-bit | 0.817504 | 0.716205 | 0.764301 | 0.637886 |
| MLX 4-bit | 0.813889 | 0.703231 | 0.754399 | 0.620687 |

BF16 and 8-bit stay close to the upstream reference on these datasets. This is not a statistical equivalence test or evidence of an accuracy improvement. The 4-bit single-vector result shows a larger loss; its paired confidence interval is entirely below zero.

## Per-dataset nDCG@5

| Model | Head | DocVQA | InfoVQA | TabFQuAD |
|---|---|---:|---:|---:|
| Upstream PyTorch FP32 (MPS) | multi | 0.595718 | 0.893154 | 0.961770 |
| Upstream PyTorch FP32 (MPS) | single | 0.438106 | 0.790317 | 0.913782 |
| MLX BF16 | multi | 0.596981 | 0.894054 | 0.962238 |
| MLX BF16 | single | 0.442867 | 0.791152 | 0.914030 |
| MLX 8-bit | multi | 0.595969 | 0.894307 | 0.962238 |
| MLX 8-bit | single | 0.441556 | 0.790798 | 0.916262 |
| MLX 4-bit | multi | 0.593757 | 0.889894 | 0.958015 |
| MLX 4-bit | single | 0.417766 | 0.781368 | 0.910558 |

[Full per-dataset metrics](benchmark-results.csv) include nDCG@5/10, Recall@1/5/10, and uncapped reciprocal rank for all 24 variant/head/dataset combinations.

## Paired differences from upstream

Differences are absolute nDCG@5 units. Percentile 95% confidence intervals use 10,000 paired bootstrap replicates, resampling relevant-page clusters within each dataset and then taking the three-dataset macro mean (seed `20261201`). Questions about the same relevant page remain together.

| Model | Head | nDCG@5 difference | Paired 95% interval |
|---|---|---:|---|
| MLX BF16 | multi | +0.000876 | [-0.000466, +0.002299] |
| MLX BF16 | single | +0.001948 | [-0.000267, +0.004333] |
| MLX 8-bit | multi | +0.000624 | [-0.000722, +0.001972] |
| MLX 8-bit | single | +0.002137 | [-0.000103, +0.004583] |
| MLX 4-bit | multi | -0.002992 | [-0.007362, +0.001228] |
| MLX 4-bit | single | -0.010838 | [-0.018545, -0.003280] |

## Method

- Model: [`ibm-granite/granite-embedding-748m-vision-r2` at `7998c8b63ecc66aa266005eff1bba8b920c1b2d5`](https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2/tree/7998c8b63ecc66aa266005eff1bba8b920c1b2d5). The source weights are BF16; the reference casts them to FP32 for computation with the official PyTorch model and processor on MPS.
- Reference includes the upstream Sentence Transformers CLS and `2_Dense` projection heads. MLX uses the native model and NumPy/Pillow processor. A two-page CPU/MPS reference preflight gave minimum token-vector cosine similarity 0.99999988 and minimum single-vector cosine similarity 1.0; this is a limited device check.
- Single-vector retrieval uses normalized 768-dimensional CLS cosine similarity. Multi-vector retrieval uses normalized 128-dimensional token vectors and MaxSim (sum over query tokens of the best document-token match), excluding padding.
- All backends use `task="query"` preprocessing, maximum text length 2048, the default 576–2880 patch budget, query batches of 16, and document batches of 2. Scoring uses float32 MLX for every backend. No approximate search, token pooling, reranking, or calibration.
- Both quantized variants use affine quantization with group size 64. The vision tower stays BF16 under the default conversion policy; eligible text/connector layers are quantized. These are not entirely 4-bit or 8-bit networks.
- Evaluation follows [the official ViDoRe QA evaluator pinned at `de1d88c14c31d9e0d761b7099fe6eb4f876f8912`](https://github.com/illuin-tech/vidore-benchmark/blob/de1d88c14c31d9e0d761b7099fe6eb4f876f8912/src/vidore_benchmark/evaluation/vidore_evaluators/vidore_evaluator_qa.py): deduplicate query texts in first-occurrence order; the last original row supplies the relevance filename; merge document scores by filename using the maximum. Repeated identical pages are encoded once.
- All per-query metrics for all 12 variant/dataset pairs and both heads were replayed against that pinned official evaluator and matched exactly. All score matrices were finite.
- The benchmarked production source files remained unchanged throughout all runs. PR preparation left those production files byte-for-byte unchanged and added documentation/results.

## Environment

| Component | Version |
|---|---|
| python | 3.12.15 |
| mlx | 0.32.2 |
| torch | 2.15.0 |
| transformers | 5.25.0 |
| pytrec-eval-terrier | 0.5.11 |
| numpy | 2.5.5 |
| pyarrow | 25.0.1 |
| Pillow | 13.0.0 |
| datasets | 5.0.1 |
| sentence-transformers | 6.3.0 |

These runs measure retrieval accuracy. They do not establish matched throughput, latency, or memory comparisons.
