# Reddit / r/LocalLLaMA

**Title:** Qwen4-35B-A3B on a single L4: 256K allocated context, IQ3 vs IQ4, EvalPlus and MTP benchmarks

I ran a single-GPU benchmarking project on a Colab NVIDIA L4 (24 GB nominal). Rather than only comparing tokens/s, I measured memory, quantization, long-context retrieval, code correctness and speculative decoding.

**The most interesting results:**

- UD-IQ3_XXS: 72.47 tok/s selected median, 4,730 MiB free at 64K in the screening run; UD-IQ4_XS: 72.17 tok/s and 1,640 MiB free (different MTP draft counts).
- 50 HumanEval + 50 MBPP paired tasks with EvalPlus 0.3.1: 84/100 vs 86/100 extended-test passes. Exact McNemar p=0.625. Not evidence of equal quality, but I favored IQ3 for headroom.
- 40 context/KV cells: 27 completed, 5 failed the memory-reserve rule, 8 OOM. IQ3 reached 262,144 allocated tokens, with 246,524 actual retrieval input tokens. Across completed cells: 81/81 markers found.
- The catch: all 27 initial strict numeric reasoning tests failed. Seven had a correct final number on manual review, often with extra text or earlier contradictions. A changed follow-up protocol got 108/108 numeric answers right, but it reused only three task types and had 0% exclusive-format compliance. Retrieval is not reasoning.
- At 4K target input, IQ3 draft-2 MTP reduced mean request time from 8.57 to 5.38 s; at 128K it was slightly slower (96.47 to 101.43 s). Cold prefill can dominate.

The repository includes per-task results, the full 40-cell matrix, source manifests, figures and an analysis regeneration script. This is an exploratory study: no full EvalPlus leaderboard claim, no BF16 reference, one GPU, and no real repo-agent benchmark yet.

Report and data: https://github.com/tuncaycelikkanat/qwen4-inference-benchmarks

I'd appreciate independent reproduction, especially on other 24 GB GPUs and with standardized long-context reasoning tasks. Which workload would you use to compare these quantizations next?

**Attachments to upload:** `03_evalplus_accuracy.png`, `05_context_fit_matrix.png`, `09_mtp_latency.png` (or the square summary if limited to one image).
