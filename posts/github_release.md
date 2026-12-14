# Release draft — v0.1.0

**Title:** Single-L4 Qwen4 inference benchmark — exploratory data release

This release documents a single-GPU exploration of four GGUF quantization configurations, paired EvalPlus coding accuracy, long-context KV-cache capacity, and MTP latency.

Included: 4 screening rows, 100 task-level paired results derived from 200 privately retained generated solutions, 40 context cells including failures, 108 follow-up reasoning trials, 10 figures in PNG/SVG, technical report and scripts to reproduce the aggregation and graphics.

Key findings: IQ3 84/100 vs IQ4 86/100 pooled extended passes; 4,730 vs 1,640 MiB free GPU memory at selected 64K profiles; IQ3 completed 262,144 allocated tokens and 246,524 actual retrieval tokens; 27/40 context cells completed. All 27 initial strict reasoning tests failed. The revised test achieved 108/108 numeric answers over three underlying tasks; exclusive-format score remained zero.

Limitations: one GPU; small fixed coding subset; no full-precision reference; selected configs differ; no real agent evaluation. No original inference notebook export included yet; data and figures are reproducible from the release. The model revision was verified upstream. Local weight checksums remain unverified. Generated coding samples are retained privately.
