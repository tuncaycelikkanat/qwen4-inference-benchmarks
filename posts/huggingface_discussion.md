# Hugging Face model discussion

**Title:** L4 field report: UD-IQ3_XXS vs UD-IQ4_XS — paired EvalPlus, KV cache and MTP

I benchmarked the reported Qwen4-35B-A3B GGUF variants on a Colab L4 using llama.cpp CUDA. The tested logs report model revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` and engine commit `467be7e230bcba3ba9464fd6b3e594b3c6ed1beb` (the model revision was verified through the Hugging Face API).

| Metric | IQ3_XXS | IQ4_XS |
|---|---:|---:|
| Model files | 26.76 GiB | 29.84 GiB |
| Selected decode median | 72.47 | 72.17 tok/s |
| Free GPU memory at 64K (screening) | 4,730 | 1,640 MiB |
| HumanEval+ subset | 42/50 | 42/50 |
| MBPP+ subset | 42/50 | 44/50 |
| Largest completed context allocation | 256K | 128K |

Both finalists used a CPU embedding-tensor override; zero CPU MoE layers does not mean full GPU residence. Selected MTP drafts were 2 and 6. IQ3/Q8_0 at 256K left 1,168 MiB free; Q4_0 left 2,768 MiB. Longest retrieval input: 246,524 tokens. All 81 markers from 27 completed cells were recovered, but all initial strict reasoning gates failed. The later 108-run numeric test only covers three underlying tasks and did not establish general reasoning quality.

The paired EvalPlus result was 84/100 vs 86/100; exact McNemar p=0.625. The scores are not full benchmark scores. Full 40-cell matrix, actual token counts, per-task evaluation results and model answers are included in the study archive. I would welcome confirmation of the recommended cache/embedding override and independent repetitions on the same revision.

Data/report: https://github.com/tuncaycelikkanat/qwen4-inference-benchmarks

Suggested attachments: context matrix and memory figure.
