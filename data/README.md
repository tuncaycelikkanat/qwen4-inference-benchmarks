# Data dictionary

All numeric results come from supplied run archives/transcripts, not a new benchmark. CSV files use UTF-8; blank numeric fields mean not measured. `context` is allocation in tokens; `target_tokens` is a requested input-size label; `prompt_tokens` is actual server-reported usage. Memory is MiB unless a field ends `_gib`.

| File | Rows / content | Meaning |
|---|---|---|
| quantization_tournament.csv | 4 | Final screening table from console. `standard_tps` initial median; `final_tps` selected median; `tokens_per_cu` reported theoretical decode proxy. CPU MoE layers and MTP draft vary. |
| tournament_repeated_runs.csv | 55 | Available per-run screening records (50 measured speeds and 5 failed MTP requests); IQ4 individual runs absent in resumed transcript. |
| evalplus_manifest.json | 100 selected IDs | EvalPlus version, seed, context, generation budget, temperature, MTP. |
| evalplus_scores.csv | 4 | Base and extended-test selected-subset results. |
| evalplus_task_pairs.csv | 100 | Selected task, boolean base and Plus outcome per model, recomputed from evaluator output. |
| evalplus_report.json | detailed report | Task lists, paired comparisons and exact p-value as exported. |
| generation_summary.csv | 4 | Generated/valid/truncated counts, output tokens and summed request timings. Effective TPS = tokens / summed request time. |
| *_samples.jsonl | Not distributed | 200 generated coding samples retained privately by the author. |
| context_manifest.json | matrix spec | Five allocation sizes, four KV formats, two models, reserve and marker positions. |
| context_matrix.csv | 40 | All cells including OOM and insufficient headroom; `success` means tests completed, not strict quality pass. Prefill/decode values refer to retrieval/long decode respectively. |
| context_results.json | 40 | Sanitized original nested results with timings, answers, marker details and strict gate. |
| context_reasoning_manual_review.csv | 27 | Original answer, post-hoc human-style reading of correct final conclusion; not the original regex score. |
| reasoning_manifest.json | 3 task specs | Exact code fragments, expected numeric answers, target lengths, requested modes. |
| reasoning_trials.csv | 108 | Numeric parse, answer, actual token usage, latency, reasoning observed, draft tokens, memory. |
| reasoning_results.json | 108 | Sanitized original run records; separate reasoning trace and runtime logfile path excluded. |
| reasoning_summary.csv | 36 | Means and accuracy for each model/target/MTP/thinking condition (3 tasks each). |
| reasoning_common.csv | 8 | Matched 4K–64K comparison (12 tasks per condition). |
| reasoning_paired.csv | 4 | On/off accuracy and improved/regressed counts for each factor/model. |
| source_checksums.json | 8 source files | SHA-256 and byte count of owner-held originals for provenance. |

`used_vram_mib + free_vram_mib` is typically 22,564 MiB in this environment; the reported physical total was 23,034 MiB. Do not force the difference to zero. `safe_configuration` is the original composite gate, not a security certification. `format_correct` in reasoning requires the whole answer to be a numeric final tag, while `correct` is the parsed numeric score. `thinking_requested` and `reasoning_observed` are distinct. `elapsed_seconds` is request wall time; engine prefill/decode TPS are distinct quantities. `cache_n` (where available) is reused prompt tokens; `tokens_cached` is not a count of cache hits.

Raw server logs and separate reasoning traces were deliberately excluded from this public-oriented package. Original archives are retained by the owner; paths and error strings removed from sanitized JSON. Generated coding samples and original evidence archives are retained privately.

## Model provenance

- `model_provenance.json`: verified Hugging Face repository,
  revision, verification date and reported upstream license.
- Upstream revision verification does not establish that local
  model-weight files are byte-identical to upstream files.

## Public audit scope

The public analysis audit validates recorded numerical outcomes,
task selections, context results and reasoning results.
The generated-code sample checks are optional and skipped when
the privately retained samples are absent.
