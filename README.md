# Running Qwen4-35B-A3B on a Single 24 GB GPU

**An empirical study of quantization, KV-cache capacity, speculative decoding, coding accuracy and compute-unit efficiency**

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSES/MIT.txt)
[![License: CC BY 4.0](https://img.shields.io/badge/Research-CC_BY_4.0-green.svg)](LICENSES/CC-BY-4.0.txt)
[![GPU](https://img.shields.io/badge/GPU-NVIDIA_L4-76B900.svg)](#experimental-setup)
[![Context](https://img.shields.io/badge/Context-256K-blue.svg)](#long-context-inference)
[![EvalPlus](https://img.shields.io/badge/EvalPlus-100_paired_tasks-orange.svg)](#coding-accuracy)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0000--3403--3263-A6CE39.svg)](https://orcid.org/0009-0000-3403-3263)

**Author:** Tuncay Çelikkanat  
**Affiliation:** Erciyes University  
**Study period:** December 2026  
**Research status:** Exploratory technical report — not peer-reviewed

[Technical Report (PDF)](report/technical_report.pdf) ·
[Methodology](REPRODUCIBILITY.md) ·
[Research Data](data/) ·
[Figures](figures/) ·
[Citation](CITATION.cff)

![Research overview](figures/10_social_summary.png)

## Overview

How far can a single 24 GB GPU be pushed when running a
35B-parameter mixture-of-experts language model?

This study investigates the practical trade-offs between
quantization, GPU memory consumption, coding accuracy,
long-context inference, KV-cache precision, multi-token
prediction (MTP), and compute-unit efficiency.

Four quantization profiles were compared on a Google Colab
NVIDIA L4 GPU. Two finalists, UD-IQ3_XXS and UD-IQ4_XS,
underwent further coding, context-capacity and reasoning
evaluations.

## Research Highlights

- Up to **262,144 tokens of allocated context** on a single NVIDIA L4.
- **246,524 actual input tokens** in the longest retrieval test.
- **84% vs. 86%** extended-test accuracy on 100 paired EvalPlus tasks.
- **72.47 vs. 72.17 tokens/s** selected decode medians.
- **3,090 MiB** more free GPU memory with IQ3 in tournament snapshots.
- **40 context/KV-cache configurations** evaluated.
- **108 follow-up reasoning requests** across three underlying task types.
- **81/81 synthetic retrieval markers** recovered across 27 completed context configurations.

These results describe the tested configurations and workloads,
not universal model capabilities.

## Experimental Setup

| Component | Configuration |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA L4 |
| Nominal VRAM | 24 GB |
| Reported GPU memory | 23,034 MiB |
| Model | Qwen4-35B-A3B |
| Architecture | Mixture of Experts (MoE) |
| Model format | GGUF |
| Quantization provider | Unsloth |
| Inference engine | llama.cpp |
| GPU architecture | CUDA SM89 |
| Parallel sequences | 1 |
| Flash Attention | Enabled |
| Maximum context allocation tested | 262,144 tokens |
| Observed compute-unit rate | 2.73 CU/hour |

Exact engine revision, recorded model provenance, inference
parameters and protocol details are documented in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

The recorded model revision was verified through the Hugging Face API on December 14, 2026. Local model-weight checksums remain unverified.

## Quantization Benchmark

Four quantization profiles were included in the tournament:

- UD-IQ3_XXS
- UD-IQ4_XS
- UD-Q4_K_XL
- UD-Q5_K_XL

![Quantization performance](figures/01_quantization_speed.png)

![GPU memory headroom](figures/02_vram_headroom.png)

### Finalist Comparison

| Metric | UD-IQ3_XXS | UD-IQ4_XS |
|---|---:|---:|
| Selected decode median | 72.47 tok/s | 72.17 tok/s |
| Free GPU memory | 4,730 MiB | 1,640 MiB |
| Pooled base tests | 96/100 | 95/100 |
| Pooled extended tests | 84/100 | 86/100 |
| Maximum completed context allocation | 262,144 | 131,072 |
| Largest follow-up reasoning target | 131,072 | 65,536 |

The selected decode medians use different optimized MTP
configurations. They are not a controlled, quantization-only
performance comparison.

## Coding Accuracy

Coding accuracy was evaluated using EvalPlus with a fixed,
paired subset of 50 HumanEval and 50 MBPP tasks per model.

| Benchmark | UD-IQ3_XXS | UD-IQ4_XS |
|---|---:|---:|
| HumanEval | 49/50 | 47/50 |
| HumanEval+ | 42/50 | 42/50 |
| MBPP | 47/50 | 48/50 |
| MBPP+ | 42/50 | 44/50 |
| Pooled base | 96% | 95% |
| Pooled extended | 84% | 86% |

![EvalPlus accuracy](figures/03_evalplus_accuracy.png)

### Paired Statistical Analysis

Across 100 paired extended-test outcomes:

| Outcome | Tasks |
|---|---:|
| Both passed | 83 |
| Both failed | 13 |
| Only IQ3 passed | 1 |
| Only IQ4 passed | 3 |

- Observed difference: +2 percentage points for IQ4.
- Exact McNemar test: p = 0.625.
- Exploratory paired bootstrap 95% interval: -2 to +6 percentage points.

![Paired outcomes](figures/04_paired_outcomes.png)

No statistically significant difference was detected.
This does not establish statistical equivalence.

These results are based on selected subsets, not the complete
HumanEval+ or MBPP+ datasets.

## Long-Context Inference

The context experiment evaluated 40 combinations:

- Two model quantizations.
- Five context allocations: 64K, 96K, 128K, 192K and 256K.
- Four KV-cache formats: f16, q8_0, q4_0 and q4_1.

![Context capacity matrix](figures/05_context_fit_matrix.png)

| Outcome | Configurations |
|---|---:|
| Completed | 27 |
| Insufficient memory headroom | 5 |
| Out of memory | 8 |
| Total | 40 |

### GPU Memory Consumption

![Context memory consumption](figures/06_iq3_context_memory.png)

### Decode Throughput

![Long-context decode throughput](figures/07_iq3_context_decode.png)

### Prefill Cost

![Long-context prefill throughput](figures/08_iq3_context_prefill.png)

The largest allocated context was 262,144 tokens.
The longest actual retrieval input contained 246,524 tokens.

All 81 synthetic retrieval markers were recovered across the
27 completed configurations.

However, retrieval success does not demonstrate reliable
reasoning over an entire 256K context.

## Reasoning Evaluation

Two distinct reasoning protocols were used.

### Initial Context Matrix

- 27 completed configurations.
- Zero strict code-reasoning passes.
- Seven numerically correct final answers identified through
  post-hoc review.

### Follow-up Controlled Evaluation

- 108 completed requests.
- Three underlying numeric reasoning tasks.
- Multiple context lengths and thinking/MTP settings.
- 108/108 correct extracted numeric answers.
- Zero passes under the exclusive-output-format criterion.

The follow-up evaluation measures repeated performance on
three controlled tasks. It is not an independent 108-task
reasoning benchmark.

## Multi-Token Prediction

MTP was evaluated separately with thinking enabled and disabled.

![MTP latency comparison](figures/09_mtp_latency.png)

The experiments indicate that MTP can substantially reduce
latency on shorter requests. Its benefit diminishes or reverses
when long-context prefill dominates total request latency.

MTP speedups are workload-dependent and should not be treated
as a constant multiplier.

## Practical Configuration

Based on the observed memory and accuracy trade-offs:

| Workload | Quantization | Context | KV cache |
|---|---|---:|---|
| Default coding | UD-IQ3_XXS | 64K | q8_0 |
| Larger projects | UD-IQ3_XXS | 128K | q8_0 |
| Experimental maximum context | UD-IQ3_XXS | 256K | q4_0 |

The 256K configuration is experimental, not a production
reliability guarantee.

The preferred configuration prioritizes GPU memory headroom,
while retaining competitive measured coding accuracy.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for inference
parameters and experimental protocols.

## Compute-Unit Efficiency

At the observed rate of 2.73 CU/hour, the selected tournament
decode medians imply approximately:

| Quantization | Theoretical decode tokens/CU |
|---|---:|
| UD-IQ3_XXS | 95,569 |
| UD-IQ4_XS | 95,164 |

These estimates assume continuous decoding at the measured
median rate.

They exclude model loading, prompt processing, idle time,
network latency and other runtime overhead. They are not
measurements of end-to-end production cost.

## Repository Structure

```text
.
├── data/                 Research data and experiment manifests
├── figures/              Publication figures in PNG and SVG
├── report/               Technical report in PDF and Markdown
├── scripts/              Analysis audit and figure generation
├── posts/                Platform-specific publication drafts
├── LICENSES/             Full license texts
├── CITATION.cff          Citation metadata
├── LICENSE               Licensing scope
├── LICENSE_NOTICE.md     Third-party rights and attribution
├── REPRODUCIBILITY.md    Experimental methodology
├── RELEASE_CHECKLIST.md  Publication checks
└── requirements.txt      Analysis dependencies
```

## Reproduce the Analysis

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt

python scripts/audit_results.py
python scripts/make_figures.py
```

These commands reproduce the recorded-data analysis and figures,
not the original inference experiments.

Original inference notebook exports are not currently included.
The available methodology documents the experimental protocol,
but full inference reproducibility has not yet been established.

Generated code samples should be treated as untrusted data and
must not be executed outside an appropriately isolated environment.

## Research Artifacts

| Artifact | Link |
|---|---|
| Technical report | [PDF](report/technical_report.pdf) |
| Editable report | [Markdown](report/technical_report.md) |
| Quantization results | [CSV](data/quantization_tournament.csv) |
| Paired coding results | [CSV](data/evalplus_task_pairs.csv) |
| Context/KV-cache matrix | [CSV](data/context_matrix.csv) |
| Reasoning trials | [CSV](data/reasoning_trials.csv) |
| Data dictionary | [Documentation](data/README.md) |
| Methodology | [Reproducibility guide](REPRODUCIBILITY.md) |
| Publication figures | [PNG and SVG](figures/) |

## Limitations

- Single GPU architecture and cloud environment.
- Limited number of quantization profiles.
- Selected EvalPlus subsets rather than complete datasets.
- No full-precision reference baseline.
- Synthetic retrieval rather than comprehensive long-context understanding.
- Three underlying tasks in the follow-up reasoning experiment.
- Limited independent performance repetitions.
- Workload-dependent speculative decoding results.
- Theoretical rather than end-to-end compute-unit efficiency.
- Original inference notebook exports are not yet available here.
- Upstream model revision verified; local model-weight checksums remain unverified.

This work is an exploratory empirical study and should not
be interpreted as a peer-reviewed result, an official leaderboard
submission, or evidence of universal model superiority.

## Citation

If you use these results, please cite the technical report.

```bibtex
@techreport{celikkanat2026qwen4,
  author = {Çelikkanat, Tuncay},
  title = {Running Qwen4-35B-A3B on a Single 24 GB GPU:
           An Empirical Study of Quantization, KV-Cache Capacity,
           Speculative Decoding, Coding Accuracy and
           Compute-Unit Efficiency},
  year = {2026},
  url = {https://github.com/tuncaycelikkanat/qwen4-inference-benchmarks}
}
```

Author: [Tuncay Çelikkanat](https://github.com/tuncaycelikkanat)  
ORCID: [0009-0000-3403-3263](https://orcid.org/0009-0000-3403-3263)  
Affiliation: Erciyes University

See [CITATION.cff](CITATION.cff) for machine-readable metadata.

## Acknowledgments

This study uses the work of the Qwen, Unsloth, llama.cpp,
EvalPlus, NVIDIA and Google Colab projects.

This is an independent evaluation. No official endorsement
by these projects or the author's affiliated institution is claimed.

## License

- Original analysis software: [MIT](LICENSES/MIT.txt).
- Original research materials: [CC BY 4.0](LICENSES/CC-BY-4.0.txt).
- Third-party materials: their respective license terms.

No model weights are redistributed.

See [LICENSE](LICENSE) and [LICENSE_NOTICE.md](LICENSE_NOTICE.md).


## Data Availability

All numerical benchmark results, task-level evaluation outcomes,
context experiments, reasoning results and analysis scripts are
included in this repository.

The 200 generated coding samples are retained privately by the
author and are not included in the public release.

The public audit reproduces the recorded statistical analysis
without executing model-generated code.

Original inference notebooks and model weights are not distributed.
