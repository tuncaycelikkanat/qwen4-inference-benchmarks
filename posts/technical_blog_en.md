# Running Qwen4-35B-A3B on a Single 24 GB GPU: what fits, what works, and what does not

A 24 GB GPU forces choices. More precise weights may leave too little room for a useful context window; faster decoding may be outweighed by cold prefill. I tested the reported Qwen4-35B-A3B GGUF quantizations on a single Colab L4 to see how those trade-offs behaved in practice.

## Quantization: the memory difference mattered more than the speed difference

| Quantization | Disk GiB | Context | CPU MoE layers | Draft | Initial tok/s | Selected tok/s | Free MiB | Tokens/CU (reported proxy) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UD-IQ3_XXS | 26.76 | 64K | 0 | 2 | 47.72 | 72.47 | 4730 | 95,569 |
| UD-IQ4_XS | 29.84 | 64K | 0 | 6 | 51.00 | 72.17 | 1640 | 95,164 |
| UD-Q4_K_XL | 33.75 | 16K | 4 | 0 | 40.93 | 50.85 | 904 | 67,051 |
| UD-Q5_K_XL | 40.23 | 16K | 8 | 0 | 37.40 | 44.34 | 772 | 58,470 |

The selected configurations are not a clean quantization-only comparison. Context, CPU MoE offload and speculative draft depth vary. Still, the two finalists' selected medians were almost identical, while IQ3 retained 3,090 MiB more free GPU memory in the screening snapshots.

![Throughput](../figures/01_quantization_speed.png)

## Coding: tests beat keywords

I selected 50 HumanEval and 50 MBPP tasks using a fixed seed, generated one solution per model and used EvalPlus 0.3.1 in a separate evaluation session. All 200 solutions parsed as Python, but syntactic validity was not correctness. IQ3 achieved 84/100 and IQ4 86/100 extended-test passes. Only four paired outcomes disagreed (83 both pass, 13 both fail, one only IQ3 and three only IQ4). Exact McNemar p=0.625. This is too little evidence to claim the models are equivalent or to rank them across all coding work.

![Coding accuracy](../figures/03_evalplus_accuracy.png)

## 256K on L4: yes, with a qualification

I swept two models, five allocated contexts and four KV formats. 27 of 40 configurations completed; five did not meet the 1,024 MiB reserve and eight encountered OOM. IQ3 completed 256K allocation with Q8_0, Q4_0 and Q4_1; IQ4 topped out at 128K under the study criteria. The longest retrieval prompt contained 246,524 tokens. Across completed cells all 81 embedded markers were found. At 256K Q4_0 left 2,768 MiB free versus 1,168 MiB for Q8_0. That is a capacity result, not a reasoning result.

![Fit matrix](../figures/05_context_fit_matrix.png)

The initial numeric code-dependency task is the more sobering result: 0/27 passed its strict format-and-answer rule. Seven had the right final number on post-hoc review. Some initially stated a wrong value and corrected themselves, while others remained wrong. A redesigned follow-up got 108/108 final numeric results right, but only used three underlying tasks, and every response violated an exclusive-tag format rule. Changing the prompt and scoring together means I cannot assign the improvement to one factor.

## MTP: look at total latency, not just decode

![Latency](../figures/09_mtp_latency.png)

In the follow-up workload, IQ3's draft-2 MTP reduced 4K mean request latency from 8.57 to 5.38 seconds. At 128K it went from 96.47 to 101.43 seconds. Cold prefill at the 256K allocation took about 208 seconds for Q8 retrieval. Long inputs are expensive even when generation is fast.

## Cost and decision

At a reported 2.73 CU/h, theoretical uninterrupted decode throughput for IQ3's selected profile is about 95.6k tokens/CU. Actual service throughput must include input processing, idle time and restarts. I chose IQ3/Q8, 64K allocation, draft 2 as a starting profile, not a validated production recommendation. 128K is available for larger inputs; 256K remains experimental. Structured tool use, safe agent execution, real repository tasks and authentication need their own validation.

This is a single-GPU exploratory study, with limited task diversity, no BF16 reference, small performance samples and no official full-dataset coding score. The repository includes the full matrix, task-level evaluation and a reproducible analysis script. Original inference notebook exports and additional replications remain follow-up work.

Data and technical report: https://github.com/tuncaycelikkanat/qwen4-inference-benchmarks
