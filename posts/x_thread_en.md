# X thread (English)

1/7 I benchmarked Qwen4-35B-A3B GGUF on a single Colab L4 (24 GB nominal): 4 quantization profiles, paired coding tests, long-context KV formats and MTP. The goal: useful inference under a real memory budget, not a peak-speed leaderboard.

2/7 IQ3 vs IQ4: selected decode medians 72.47 vs 72.17 tok/s; free VRAM 4,730 vs 1,640 MiB at 64K. MTP drafts differ (2 vs 6). Similar throughput, very different headroom.

3/7 EvalPlus: 50 HumanEval + 50 MBPP tasks per model. Extended passes: IQ3 84/100, IQ4 86/100. Exact McNemar p=0.625. No significant difference detected; not proof of equivalence or a full-dataset score.

4/7 40 context/KV configurations: 27 completed, 5 below VRAM reserve, 8 OOM. IQ3 completed 256K allocation. Largest retrieval prompt: 246,524 actual tokens. 81/81 markers found across completed runs.

5/7 Important caveat: all 27 original strict reasoning checks failed. Seven ended at the correct numeric value on manual review. A revised follow-up got 108/108 numeric answers, but reused only 3 task types. Retrieval != reasoning.

6/7 MTP at 4K reduced IQ3 mean request time from 8.57 to 5.38 s. At 128K: 96.47 vs 101.43 s. Cold prefill dominates long inputs; speculative decoding is not an end-to-end speed guarantee.

7/7 I released analysis-ready data, figures and a technical report, with limitations and reproducibility notes: https://github.com/tuncaycelikkanat/qwen4-inference-benchmarks. Independent replications welcome. Single-GPU exploratory study; real repo-agent benchmark remains future work.

Suggested graphics: post 1 `10_social_summary.png`, post 3 `03_evalplus_accuracy.png`, post 4 `05_context_fit_matrix.png`, post 6 `09_mtp_latency.png`. Remove these editorial notes before posting.
