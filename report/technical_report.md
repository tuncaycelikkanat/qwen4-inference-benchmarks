# Running Qwen4-35B-A3B on a Single 24 GB GPU

## An empirical study of quantization, KV-cache capacity, speculative decoding, coding accuracy and compute-unit efficiency

**Tuncay Çelikkanat**

Erciyes University, Türkiye

ORCID: [0009-0000-3403-3263](https://orcid.org/0009-0000-3403-3263)

**Independent technical report · Version 1.0.0 · December 2026**

Research repository: [GitHub](https://github.com/tuncaycelikkanat/qwen4-inference-benchmarks)

Research materials: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

*Exploratory empirical study — not peer-reviewed.*

## Abstract

We benchmarked four reported Qwen4-35B-A3B GGUF quantizations on a Google Colab NVIDIA L4 (nominal 24 GB), then compared two finalists using a fixed, paired EvalPlus subset, a 40-cell context/KV matrix, and 108 follow-up reasoning requests. UD-IQ3_XXS and UD-IQ4_XS achieved 84/100 and 86/100 pooled extended-test passes (exact McNemar p = 0.625). Selected decode medians were 72.47 and 72.17 tokens/s, with 4,730 and 1,640 MiB free GPU memory in the tournament snapshots. IQ3 completed retrieval and decode at a 262,144-token allocated context; the longest submitted retrieval prompt contained 246,524 tokens. Across the 27 completed matrix cells, 81/81 markers were recovered, but zero cells passed the initial strict code-reasoning gate. A subsequent protocol using final-answer tags returned 108/108 correct numeric answers across just three underlying task types; all 108 failed an exclusive-format rule. This is an exploratory single-GPU study, not a general reasoning or full-dataset leaderboard claim.

## Research questions

How much usable context can a single L4 sustain under different KV formats? What is the measured accuracy/headroom trade-off of two GGUF finalists? Does speculative decoding improve actual request latency at different input lengths? Which conclusions survive strict separation of retrieval, reasoning, and answer format?

## Methodology

### Environment and provenance

- Platform: Google Colab, NVIDIA L4; reported total 23,034 MiB, free 22,564 MiB at empty-runtime snapshot; 52.96 GiB host RAM, 47.32 GiB available at context-test start. GPU memory is reported in binary MiB/GiB, marketed GPU capacity in GB. Snapshots are not peak-memory telemetry.
- Reported engine: llama.cpp CUDA, commit `467be7e230bcba3ba9464fd6b3e594b3c6ed1beb` (public commit verified). Build targeted SM89 (Ada); CPU embedding override `-ot per_layer_token_embd=CPU`. Thus zero CPU MoE layers does not mean every tensor resided on the GPU.
- Reported GGUF source: `unsloth/Qwen4-35B-A3B-GGUF`, revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (revision recorded in tournament logs and verified through the Hugging Face revision API on December 14, 2026; local weight checksums not verified). Model names are those of the supplied run, not an independently authenticated model release. Do not infer exact active-parameter count from the filename alone.
- Core flags in context/reasoning notebooks: `-ngl 999 -ot per_layer_token_embd=CPU -np 1 -fa on -b 512 -ub 256 --jinja --cache-ram 0`; `-ctk` and `-ctv` set together; `-t min(cpu_count,8)`; localhost only. MTP when enabled: `--spec-type draft-mtp --spec-draft-n-max N`. The pinned engine can expose flags different from current upstream documentation.
- Cost: 2.73 CU/h is the reported L4 session rate. All CU estimates are elapsed hours multiplied by this rate; they are not account billing records. Exclude idle time, setup and storage unless explicitly included in wall time.

### Quantization screening

Four selected profiles were retained in the tournament leaderboard. The larger K-quants required context reductions and CPU expert offloading. Initial speeds were measured without MTP; selected profiles were measured again after a small draft sweep, with five final speed runs. IQ3 selected draft 2; IQ4 draft 6; both larger profiles selected MTP off. For the three models covered by the resumed console transcript, raw repeated-run and failed startup details are available in the owner-held source log; the IQ4 per-run trace is not present in that resumed transcript. The resumed transcript contains 50 measured speed observations and five failed MTP requests across IQ3, Q4_K_XL and Q5_K_XL. IQ3 selected runs were 83.08, 95.21, 72.47, 64.69 and 61.41 tok/s, illustrating variation. All five attempted MTP draft settings for Q5_K_XL returned request failures. See `data/tournament_repeated_runs.csv` for the recorded sweep, including failures. No claim that a selected profile is globally optimal. Eight coding keyword/proxy checks, five mock tool calls, one multistep mock protocol and four retrieval checks were preliminary checks, not executable code correctness or real repository validation.

### Executable coding evaluation

EvalPlus 0.3.1; HumanEvalPlus v0.1.10 (164 available tasks), MbppPlus v0.2.0 (378 available tasks). Fixed seed 42, 50 unique tasks randomly selected per dataset, sorted task IDs in `data/evalplus_manifest.json`; identical selections for both models. One completion per task, temperature 0, maximum 4,096 generated tokens, context 65,536, Q8 KV, MTP off, thinking requested off. Prompt requested complete Python implementation, original function signature, imports as needed and no explanations/test cases. Responses were sanitized by EvalPlus, checked with Python AST parsing, and evaluated using the exported JSONL in a separate CPU session. The generation summary records syntax and finish reason; AST validity is not correctness. Unselected placeholder rows in the evaluation input are excluded from all reported denominators. For each selected task, base status must equal pass; a Plus pass requires both base and plus status pass. The pooled score equally weights 50 tasks from each dataset; it is an analysis-specific measure. Generated code was not re-executed during publication preparation; existing evaluator statuses were read and independently aggregated. An isolated evaluation environment should be used for reruns.

### Context/KV matrix

Two models × five allocated capacities (65,536; 98,304; 131,072; 196,608; 262,144) × four symmetric KV formats (`q8_0`, `q4_0`, `q4_1`, `f16`) = 40 configurations. Draft 2, no CPU MoE offload. Initial warm-up followed by a 1,024 MiB free-GPU-memory requirement. The script attempted all cells, including cells beyond earlier OOMs. The 27 completed cells each performed: (A) tokenizer-derived filler near 94% of context with unique deterministic markers at approximately 10%, 50%, 90%; `/completion` with max 128 output tokens; success = expected marker string appears in output; order and extra text not checked. (B) a three-file pricing dependency calculation, fragments near 5%, 50%, 95% of filler at roughly 90% capacity; `/v1/chat/completions`, thinking requested off, max 256 tokens. Strict answer regex accepted only 369 or 369.0 after stripping Markdown bold delimiters. (C) long decode of an engineering explanation with ~90% filler and up to 512 output tokens. Temperature 0; cache_prompt false; timings from llama.cpp. A complete cell could still fail the composite safety gate. Capacity and retrieval, logical correctness, and format compliance are separate outcomes. No GPU peak or user-facing time-to-first-token trace was collected; prefill milliseconds are an engine timing, not an exact TTFT measure.

### Follow-up reasoning/MTP experiment

Two models; target lengths 4,096, 16,384, 32,768, 65,536 and IQ3-only 131,072; thinking requested true/false; draft 0/2; Q8 KV. Server contexts fixed to 163,840 (IQ3) and 98,304 (IQ4). Three deterministic Python dependency tasks (pricing, capacity/retries, inventory), expected answers 369, 768 and 154. Background seeded with `42 + target` (builder invoked with target minus 512); fragments at 10%, 50%, 90%. Prompt requested numeric answer within `<final>...</final>` tags. Temperature 0, seed 42, max output 2,048, cache_prompt false. Strict rule was exclusive numeric tag content; semantic parser took the last numeric final tag, or a standalone final numeric line. Separate reasoning field or inline thinking counted as reasoning observed. 60 IQ3 and 48 IQ4 requests = 108, but only three underlying tasks; the common-length comparison contains 12 matched observations per model/MTP/thinking condition. Actual prompt lengths were ~3,743–3,776 (4K target) through 130,719–130,752 (128K target), not exactly the target label. This experiment changed filler, fragment positions, output budget and prompt/score protocol relative to the first matrix; it cannot isolate the cause of the improvement.


## Results

Table shorthand: the four profiles carry the `UD-` prefix in the source files. “Low reserve” is the original `insufficient_headroom` status. K denotes 1,024 tokens.

### 1. Quantization screening

| Quantization | Disk GiB | Context | CPU MoE | Draft | Initial t/s | Selected t/s | Free MiB | Tok/CU proxy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IQ3_XXS | 26.76 | 64K | 0 | 2 | 47.72 | 72.47 | 4730 | 95,569 |
| IQ4_XS | 29.84 | 64K | 0 | 6 | 51.00 | 72.17 | 1640 | 95,164 |
| Q4_K_XL | 33.75 | 16K | 4 | 0 | 40.93 | 50.85 | 904 | 67,051 |
| Q5_K_XL | 40.23 | 16K | 8 | 0 | 37.40 | 44.34 | 772 | 58,470 |

IQ3 uses 3,090 MiB less GPU memory than IQ4 in the selected tournament snapshots (3.02 GiB). Selected decode medians differ by 0.30 tok/s; MTP draft counts differ. IQ3's initial median 47.72 vs selected 72.47 is a 51.9% decode-rate increase for these profiles, not an end-to-end speedup. IQ4's 51.00 vs 72.17 is 41.5%. The Q4_K_XL and Q5_K_XL selected speeds are both MTP-off reruns, so their changes cannot be attributed to MTP. Mock tool-call checks: IQ3 5/5, IQ4 5/5, Q4_K_XL 3/5, Q5_K_XL 5/5; multistep passed for all except Q5_K_XL. All four passed the eight keyword checks and retrieval proxies. Those preliminary checks should not be used as a coding-accuracy benchmark.

![Quantization throughput](../figures/01_quantization_speed.png)
![Memory headroom](../figures/02_vram_headroom.png)

### 2. Coding accuracy and throughput

| Model | Dataset | n | Base passed | Plus passed | Base % | Plus % |
| --- | --- | --- | --- | --- | --- | --- |
| IQ3_XXS | humaneval | 50 | 49 | 42 | 98 | 84 |
| IQ3_XXS | mbpp | 50 | 47 | 42 | 94 | 84 |
| IQ4_XS | humaneval | 50 | 47 | 42 | 94 | 84 |
| IQ4_XS | mbpp | 50 | 48 | 44 | 96 | 88 |

- IQ3: 96/100 base and 84/100 Plus. IQ4: 95/100 base and 86/100 Plus.
- 83 both pass, 13 both fail, 1 only IQ3 passes (HumanEval/118), 3 only IQ4 passes (HumanEval/89, Mbpp/581, Mbpp/781). Two-sided exact McNemar p = 0.625 (binomial test on 4 discordant pairs). The observed paired difference is +2 points for IQ4. A descriptive 95% stratified paired bootstrap percentile interval is approximately -2 to +6 percentage points (100,000 resamples, RNG seed 42, sampled within dataset). It assumes exchangeability of tasks within each sampled dataset; it is not proof of equivalence or a population guarantee.
- All 200 generation records were reported syntax-valid, with zero truncated completions. IQ3 produced 9,515 output tokens in 212.08 summed request seconds (44.86 effective tok/s), IQ4 10,720 in 235.03 seconds (45.61). IQ3 used 11.24% fewer output tokens and 9.76% less summed request time; these timings include API and prompt processing and are not raw engine decode rates. Generation wall time 9.29 minutes, estimated 0.423 CU; CPU evaluation 4.47 minutes (not assigned GPU CU).

| Model | Dataset | Tokens | Time s | Effective tok/s | Syntax valid | Truncated |
| --- | --- | --- | --- | --- | --- | --- |
| IQ3_XXS | humaneval | 7161 | 154.40 | 46.38 | 50 | 0 |
| IQ3_XXS | mbpp | 2354 | 57.68 | 40.81 | 50 | 0 |
| IQ4_XS | humaneval | 6704 | 147.69 | 45.39 | 50 | 0 |
| IQ4_XS | mbpp | 4016 | 87.34 | 45.98 | 50 | 0 |

![EvalPlus accuracy](../figures/03_evalplus_accuracy.png)
![Paired outcomes](../figures/04_paired_outcomes.png)

### 3. Context allocation, memory and prefill

27/40 completed; five started but did not meet the free-memory threshold; eight encountered CUDA OOM. All 27 recovered all three markers, 81/81 total. Strict composite gate: 0/27. IQ3 completed at 256K with Q8_0, Q4_0 and Q4_1; IQ4 completed up to 128K with Q4_0/Q4_1 and 96K with Q8_0. F16 limits under the reserve criterion were 128K (IQ3) and 64K (IQ4). At 256K IQ3/Q8 had 1,168 MiB free, 1,183.46 prefill tok/s and 54.38 long-decode tok/s. IQ3/Q4_0 had 2,768 MiB free, 1,201.10 prefill tok/s and 58.19 long-decode tok/s; Q4_1 had 2,570 MiB free and 39.04 long-decode tok/s. The 246,524-token maximum retrieval prompt used about 94% of 262,144 allocated capacity. Cold retrieval prefill for IQ3/Q8 increased from 45.48 s (64K) to 208.31 s (256K). None of these figures establish broad 256K reasoning competence.

![Matrix](../figures/05_context_fit_matrix.png)
![IQ3 VRAM](../figures/06_iq3_context_memory.png)
![IQ3 decode](../figures/07_iq3_context_decode.png)
![IQ3 prefill](../figures/08_iq3_context_prefill.png)

### 4. Why retrieval success was not enough

All 27 initial matrix reasoning responses failed the predeclared strict gate. Post-hoc reading of the final numeric conclusion identifies seven correct final values (five IQ3, two IQ4); the remaining twenty ended with incorrect results. Several of the seven contain contradictory early answers, so this is not a replacement for the strict score. Example: IQ3/Q8 at 64K began with 130.5 but corrected to 369.0; at 96K it answered 147.0. At 256K the Q8 response calculated 369 with an explanation and failed the exclusive-number gate. Preserve both outcome definitions. The full texts and manual labels are in `data/context_reasoning_manual_review.csv`.

### 5. Follow-up reasoning and MTP

All 108 follow-up requests had a single valid final tag and correct numeric result. All 108 failed the exclusive-format check, which disallowed explanatory content outside the tag even though the instruction did not expressly prohibit it. Thinking observations: 54/54 requested-on contained a reasoning field/trace and 54/54 requested-off did not. No response reached the output-length finish reason; no request errors were reported. For the draft-2 requests, total recorded draft tokens 9,032; accepted 8,365 (92.61% weighted acceptance across this synthetic workload). This is not a speed ratio.

| Model | MTP | Thinking | Tasks | Accuracy % | Mean latency s | Mean tokens |
| --- | --- | --- | --- | --- | --- | --- |
| IQ4_XS | 2 | off | 12 | 100 | 21.53 | 222.17 |
| IQ4_XS | 2 | on | 12 | 100 | 21.85 | 230.00 |
| IQ4_XS | 0 | off | 12 | 100 | 22.34 | 233.08 |
| IQ4_XS | 0 | on | 12 | 100 | 22.55 | 256.17 |
| IQ3_XXS | 2 | off | 12 | 100 | 23.21 | 232.92 |
| IQ3_XXS | 2 | on | 12 | 100 | 23.99 | 287.50 |
| IQ3_XXS | 0 | off | 12 | 100 | 24.18 | 233.58 |
| IQ3_XXS | 0 | on | 12 | 100 | 25.07 | 294.00 |

For IQ3 thinking-off, draft 2 changed mean request time from 8.57 to 5.38 s (4K, -37.2%), 14.77 to 13.74 s (16K, -7.0%), 26.05 to 25.26 s (32K, -3.0%), 47.34 to 48.45 s (64K, +2.3%), and 96.47 to 101.43 s (128K, +5.1%). On matched common inputs, IQ3 draft-2 thinking-off averaged 23.21 s vs 24.18 s draft-0; IQ4 21.53 vs 22.34 s. These are descriptive, not repeated-run uncertainty estimates. No detectable accuracy loss in this easy workload does not establish MTP equivalence on harder coding tasks. Thinking had no measurable numeric benefit because all conditions hit the ceiling. It also cannot be concluded that thinking is unnecessary generally.

![MTP latency](../figures/09_mtp_latency.png)

### 6. Cost and practical interpretation

The tournament transcript reports 33.09 min / 1.506 CU (resumed tournament); generation 9.29 min / 0.423 CU; context matrix 130.24 min / 5.9258 CU; follow-up reasoning 59.59 min / 2.711 CU. These observed/exported wall-time estimates total 232.21 minutes and about 10.566 CU for these listed stages, not the entire project (initial experiments, recovery, CPU evaluation, idle time and other downloads are excluded). Recovery was separately reported as 22.97 min / 1.045 CU. The tournament's theoretical tokens/CU column (95,569 IQ3 and 95,164 IQ4) assumes uninterrupted selected decode speed and reported rate; direct calculation from the rounded medians gives ~95.6k and ~95.2k. Actual usable output per CU depends on prefill, idle time, requests, model reloads and failures. No claims about future Colab rates or other GPU prices.

Suggested starting profile for this tested L4: IQ3, allocated 64K, Q8 K/V, draft 2, one slot, flash attention; 128K Q8 as an exploratory large-input profile, and 256K Q4_0 only when memory/capacity matters. Keep input length plus generated tokens within allocation. Agent behavior, structured tool contracts, production security and latency under realistic workloads remain unvalidated. There is no proof IQ3 is universally better than IQ4; this choice optimizes measured local headroom at close subset accuracy.


## Limitations and threats to validity

1. One GPU class, one Colab environment, no controlled cross-hardware replication or BF16 baseline; runtime image, drivers, compiler flags, and clocks may vary. GPU memory snapshots and temperature readings are not peak or power measurements.
2. Four quantization profiles differ simultaneously in CPU expert offload, context and draft depth; final decode medians from small selected sweeps suffer from selection effects and workload differences. The initial Qwen3.8/Ollama comparison was a pilot and its raw report is absent from the supplied archives; it is excluded from headline comparisons. The earlier setup script contains a fallback baseline, not independent evidence. No claim that the model is fully GPU resident.
3. Only 50/164 HumanEval+ and 50/378 MBPP+ selected tasks, one completion each, no contamination assessment or robustness across seeds. McNemar p=0.625 cannot prove equivalence; no formal noninferiority design. The bootstrap interval is exploratory.
4. Marker lookup is easy lexical retrieval; one marker set per cell, synthetic repetitive filler, no false-positive or order check. Long-context quality should use a standard benchmark with diverse tasks and positions. The first reasoning gate confounded exact formatting and numeric quality. Manual rescoring is post-hoc. Follow-up changes multiple conditions; 108 runs are not 108 independent questions.
5. Only three reasoning tasks and no executable real repository/agent benchmark. Format compliance was 0% under exclusive-tag scoring; a validated tool/JSON schema and adversarial prompt/permission checks are still needed. No claim of safe production deployment.
6. No validated throughput under concurrent clients, warm prompt caches, TTFT distribution, sustained thermals, peak memory, or end-to-end token/CU billing. Reported CU/h is session-specific; rates may change. All results should be reproduced under the same revision and protocol.
7. The engine commit and reported Hugging Face revision were verified upstream. Local model-weight checksums remain unverified. Original notebook exports and full early pilot logs are not included. Public archive contains sanitized data and analysis reproduction, not a byte-identical inference notebook. Check upstream model/data terms before redistributing generated samples or log excerpts. No model weights are distributed.

## Next research steps

Pre-register the comparison protocol and task subsets; run complete EvalPlus suites with paired tasks, repeat performance trials under fixed context and offload, capture peak VRAM and per-request timing, use standard long-context tasks, repeat on a second hardware class with higher-precision reference, and test legitimate software-maintenance repositories under least-privilege tool permissions. Separate quality, speed and cost objectives. Publish raw experiment scripts with pinned dependencies and a machine-readable environment record after author review.


## References and evidence

- EvalPlus project and evaluation documentation: https://github.com/evalplus/evalplus ; https://evalplus.github.io/ (consulted for benchmark definition; scores are local, not copied from the public leaderboard).
- Dataset releases: https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10 and https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0 (as recorded in generation log).
- llama.cpp engine commit: https://github.com/ggml-org/llama.cpp/commit/467be7e230bcba3ba9464fd6b3e594b3c6ed1beb ; current speculative decoding documentation: https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md ; server documentation: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md .
- GGUF repository as reported in local logs: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF ; revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (verified through the Hugging Face revision API on December 14, 2026).
- Primary experimental evidence: supplied tournament console transcript; coding-generation ZIP; final EvalPlus ZIP; context matrix ZIP and console log; follow-up reasoning ZIP. SHA-256 identifiers in `data/source_checksums.json`. Raw server logs retained by study owner; public data has runtime paths, standalone reasoning traces, and raw server logs removed. Source records, not a new inference rerun, underlie the figures. No private account balance or personal machine identifiers are included.


## Appendix A — all 40 context configurations

| Model | KV | Ctx | Status | Free MiB | Prefill t/s | Decode t/s | Retrieved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| IQ3_XXS | q8_0 | 64K | success | 4756 | 1356.82 | 92.20 | 3/3 |
| IQ3_XXS | q8_0 | 96K | success | 4174 | 1381.93 | 56.60 | 3/3 |
| IQ3_XXS | q8_0 | 128K | success | 3572 | 1337.96 | 54.32 | 3/3 |
| IQ3_XXS | q8_0 | 192K | success | 2372 | 1258.69 | 56.73 | 3/3 |
| IQ3_XXS | q8_0 | 256K | success | 1168 | 1183.46 | 54.38 | 3/3 |
| IQ3_XXS | q4_0 | 64K | success | 5156 | 1428.57 | 61.33 | 3/3 |
| IQ3_XXS | q4_0 | 96K | success | 4774 | 1385.31 | 64.78 | 3/3 |
| IQ3_XXS | q4_0 | 128K | success | 4372 | 1348.57 | 55.53 | 3/3 |
| IQ3_XXS | q4_0 | 192K | success | 3572 | 1264.98 | 67.73 | 3/3 |
| IQ3_XXS | q4_0 | 256K | success | 2768 | 1201.10 | 58.19 | 3/3 |
| IQ3_XXS | q4_1 | 64K | success | 5108 | 1424.80 | 77.80 | 3/3 |
| IQ3_XXS | q4_1 | 96K | success | 4700 | 1392.64 | 53.75 | 3/3 |
| IQ3_XXS | q4_1 | 128K | success | 4274 | 1347.22 | 50.48 | 3/3 |
| IQ3_XXS | q4_1 | 192K | success | 3424 | 1273.82 | 42.12 | 3/3 |
| IQ3_XXS | q4_1 | 256K | success | 2570 | 1197.08 | 39.04 | 3/3 |
| IQ3_XXS | f16 | 64K | success | 4146 | 1456.67 | 88.22 | 3/3 |
| IQ3_XXS | f16 | 96K | success | 3204 | 1432.94 | 76.85 | 3/3 |
| IQ3_XXS | f16 | 128K | success | 2274 | 1399.04 | 62.73 | 3/3 |
| IQ3_XXS | f16 | 192K | Low reserve | 436 | — | — | — |
| IQ3_XXS | f16 | 256K | oom | — | — | — | — |
| IQ4_XS | q8_0 | 64K | success | 1670 | 1408.26 | 52.75 | 3/3 |
| IQ4_XS | q8_0 | 96K | success | 1088 | 1487.40 | 54.89 | 3/3 |
| IQ4_XS | q8_0 | 128K | Low reserve | 506 | — | — | — |
| IQ4_XS | q8_0 | 192K | oom | — | — | — | — |
| IQ4_XS | q8_0 | 256K | oom | — | — | — | — |
| IQ4_XS | q4_0 | 64K | success | 2070 | 1540.97 | 59.36 | 3/3 |
| IQ4_XS | q4_0 | 96K | success | 1688 | 1498.90 | 61.52 | 3/3 |
| IQ4_XS | q4_0 | 128K | success | 1286 | 1448.71 | 61.44 | 3/3 |
| IQ4_XS | q4_0 | 192K | Low reserve | 512 | — | — | — |
| IQ4_XS | q4_0 | 256K | oom | — | — | — | — |
| IQ4_XS | q4_1 | 64K | success | 2022 | 1539.11 | 53.12 | 3/3 |
| IQ4_XS | q4_1 | 96K | success | 1614 | 1499.29 | 49.52 | 3/3 |
| IQ4_XS | q4_1 | 128K | success | 1188 | 1446.22 | 62.88 | 3/3 |
| IQ4_XS | q4_1 | 192K | Low reserve | 364 | — | — | — |
| IQ4_XS | q4_1 | 256K | oom | — | — | — | — |
| IQ4_XS | f16 | 64K | success | 1060 | 1571.88 | 70.37 | 3/3 |
| IQ4_XS | f16 | 96K | Low reserve | 138 | — | — | — |
| IQ4_XS | f16 | 128K | oom | — | — | — | — |
| IQ4_XS | f16 | 192K | oom | — | — | — | — |
| IQ4_XS | f16 | 256K | oom | — | — | — | — |

## Appendix B — all 36 follow-up condition summaries

| Model | Target | MTP | Thinking | Passed/n | Mean latency s | Format % |
| --- | --- | --- | --- | --- | --- | --- |
| IQ3_XXS | 4K | 0 | off | 3/3 | 8.57 | 0 |
| IQ3_XXS | 4K | 0 | on | 3/3 | 8.16 | 0 |
| IQ3_XXS | 4K | 2 | off | 3/3 | 5.38 | 0 |
| IQ3_XXS | 4K | 2 | on | 3/3 | 6.03 | 0 |
| IQ3_XXS | 16K | 0 | off | 3/3 | 14.77 | 0 |
| IQ3_XXS | 16K | 0 | on | 3/3 | 15.83 | 0 |
| IQ3_XXS | 16K | 2 | off | 3/3 | 13.74 | 0 |
| IQ3_XXS | 16K | 2 | on | 3/3 | 14.01 | 0 |
| IQ3_XXS | 32K | 0 | off | 3/3 | 26.05 | 0 |
| IQ3_XXS | 32K | 0 | on | 3/3 | 25.99 | 0 |
| IQ3_XXS | 32K | 2 | off | 3/3 | 25.26 | 0 |
| IQ3_XXS | 32K | 2 | on | 3/3 | 25.58 | 0 |
| IQ3_XXS | 64K | 0 | off | 3/3 | 47.34 | 0 |
| IQ3_XXS | 64K | 0 | on | 3/3 | 50.31 | 0 |
| IQ3_XXS | 64K | 2 | off | 3/3 | 48.45 | 0 |
| IQ3_XXS | 64K | 2 | on | 3/3 | 50.33 | 0 |
| IQ3_XXS | 128K | 0 | off | 3/3 | 96.47 | 0 |
| IQ3_XXS | 128K | 0 | on | 3/3 | 98.14 | 0 |
| IQ3_XXS | 128K | 2 | off | 3/3 | 101.43 | 0 |
| IQ3_XXS | 128K | 2 | on | 3/3 | 102.91 | 0 |
| IQ4_XS | 4K | 0 | off | 3/3 | 8.34 | 0 |
| IQ4_XS | 4K | 0 | on | 3/3 | 6.32 | 0 |
| IQ4_XS | 4K | 2 | off | 3/3 | 4.87 | 0 |
| IQ4_XS | 4K | 2 | on | 3/3 | 4.73 | 0 |
| IQ4_XS | 16K | 0 | off | 3/3 | 13.78 | 0 |
| IQ4_XS | 16K | 0 | on | 3/3 | 15.03 | 0 |
| IQ4_XS | 16K | 2 | off | 3/3 | 12.56 | 0 |
| IQ4_XS | 16K | 2 | on | 3/3 | 12.60 | 0 |
| IQ4_XS | 32K | 0 | off | 3/3 | 23.46 | 0 |
| IQ4_XS | 32K | 0 | on | 3/3 | 24.06 | 0 |
| IQ4_XS | 32K | 2 | off | 3/3 | 23.24 | 0 |
| IQ4_XS | 32K | 2 | on | 3/3 | 23.76 | 0 |
| IQ4_XS | 64K | 0 | off | 3/3 | 43.78 | 0 |
| IQ4_XS | 64K | 0 | on | 3/3 | 44.79 | 0 |
| IQ4_XS | 64K | 2 | off | 3/3 | 45.44 | 0 |
| IQ4_XS | 64K | 2 | on | 3/3 | 46.31 | 0 |

## Appendix C — machine-readable records

See `../data/README.md` for field semantics and `../REPRODUCIBILITY.md` for reconstruction details.
