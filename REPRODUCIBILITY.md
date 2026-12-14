# Reproduction protocol

This is a reconstruction from the supplied experiment scripts, manifests and console outputs, not a guarantee of byte-identical replay. Analysis is independently reproducible from the released data. For inference replay, the owner should attach the original Colab `.ipynb` exports, exact environment output and early pilot raw JSON, then verify this protocol against them.

### Environment and provenance

- Platform: Google Colab, NVIDIA L4; reported total 23,034 MiB, free 22,564 MiB at empty-runtime snapshot; 52.96 GiB host RAM, 47.32 GiB available at context-test start. GPU memory is reported in binary MiB/GiB, marketed GPU capacity in GB. Snapshots are not peak-memory telemetry.
- Reported engine: llama.cpp CUDA, commit `467be7e230bcba3ba9464fd6b3e594b3c6ed1beb` (public commit verified). Build targeted SM89 (Ada); CPU embedding override `-ot per_layer_token_embd=CPU`. Thus zero CPU MoE layers does not mean every tensor resided on the GPU.
- Reported GGUF source: `unsloth/Qwen4-35B-A3B-GGUF`, revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (revision recorded in tournament logs and verified through the Hugging Face revision API on December 14, 2026; local weight checksums not verified). Model names are those of the supplied run, not an independently authenticated model release. Do not infer exact active-parameter count from the filename alone.
- Core flags in context/reasoning notebooks: `-ngl 999 -ot per_layer_token_embd=CPU -np 1 -fa on -b 512 -ub 256 --jinja --cache-ram 0`; `-ctk` and `-ctv` set together; `-t min(cpu_count,8)`; localhost only. MTP when enabled: `--spec-type draft-mtp --spec-draft-n-max N`. The pinned engine can expose flags different from current upstream documentation.
- Cost: 2.73 CU/h is the reported L4 session rate. All CU estimates are elapsed hours multiplied by this rate; they are not account billing records. Exclude idle time, setup and storage unless explicitly included in wall time.

### Quantization screening

Four selected profiles were retained in the tournament leaderboard. The larger K-quants required context reductions and CPU expert offloading. Initial speeds were measured without MTP; selected profiles were measured again after a small draft sweep, with five final speed runs. IQ3 selected draft 2; IQ4 draft 6; both larger profiles selected MTP off. For the three models covered by the resumed console transcript, raw repeated-run and failed startup details are available in the owner-held source log; the IQ4 per-run trace is not present in that resumed transcript. The available per-run transcript was transcribed into `data/tournament_repeated_runs.csv` (50 measured observations and five failed MTP requests). No claim that a selected profile is globally optimal. Eight coding keyword/proxy checks, five mock tool calls, one multistep mock protocol and four retrieval checks were preliminary checks, not executable code correctness or real repository validation.

### Executable coding evaluation

EvalPlus 0.3.1; HumanEvalPlus v0.1.10 (164 available tasks), MbppPlus v0.2.0 (378 available tasks). Fixed seed 42, 50 unique tasks randomly selected per dataset, sorted task IDs in `data/evalplus_manifest.json`; identical selections for both models. One completion per task, temperature 0, maximum 4,096 generated tokens, context 65,536, Q8 KV, MTP off, thinking requested off. Prompt requested complete Python implementation, original function signature, imports as needed and no explanations/test cases. Responses were sanitized by EvalPlus, checked with Python AST parsing, and evaluated using the exported JSONL in a separate CPU session. The generation summary records syntax and finish reason; AST validity is not correctness. Unselected placeholder rows in the evaluation input are excluded from all reported denominators. For each selected task, base status must equal pass; a Plus pass requires both base and plus status pass. The pooled score equally weights 50 tasks from each dataset; it is an analysis-specific measure. Generated code was not re-executed during publication preparation; existing evaluator statuses were read and independently aggregated. An isolated evaluation environment should be used for reruns.

### Context/KV matrix

Two models × five allocated capacities (65,536; 98,304; 131,072; 196,608; 262,144) × four symmetric KV formats (`q8_0`, `q4_0`, `q4_1`, `f16`) = 40 configurations. Draft 2, no CPU MoE offload. Initial warm-up followed by a 1,024 MiB free-GPU-memory requirement. The script attempted all cells, including cells beyond earlier OOMs. The 27 completed cells each performed: (A) tokenizer-derived filler near 94% of context with unique deterministic markers at approximately 10%, 50%, 90%; `/completion` with max 128 output tokens; success = expected marker string appears in output; order and extra text not checked. (B) a three-file pricing dependency calculation, fragments near 5%, 50%, 95% of filler at roughly 90% capacity; `/v1/chat/completions`, thinking requested off, max 256 tokens. Strict answer regex accepted only 369 or 369.0 after stripping Markdown bold delimiters. (C) long decode of an engineering explanation with ~90% filler and up to 512 output tokens. Temperature 0; cache_prompt false; timings from llama.cpp. A complete cell could still fail the composite safety gate. Capacity and retrieval, logical correctness, and format compliance are separate outcomes. No GPU peak or user-facing time-to-first-token trace was collected; prefill milliseconds are an engine timing, not an exact TTFT measure.

### Follow-up reasoning/MTP experiment

Two models; target lengths 4,096, 16,384, 32,768, 65,536 and IQ3-only 131,072; thinking requested true/false; draft 0/2; Q8 KV. Server contexts fixed to 163,840 (IQ3) and 98,304 (IQ4). Three deterministic Python dependency tasks (pricing, capacity/retries, inventory), expected answers 369, 768 and 154. Background seeded with `42 + target` (builder invoked with target minus 512); fragments at 10%, 50%, 90%. Prompt requested numeric answer within `<final>...</final>` tags. Temperature 0, seed 42, max output 2,048, cache_prompt false. Strict rule was exclusive numeric tag content; semantic parser took the last numeric final tag, or a standalone final numeric line. Separate reasoning field or inline thinking counted as reasoning observed. 60 IQ3 and 48 IQ4 requests = 108, but only three underlying tasks; the common-length comparison contains 12 matched observations per model/MTP/thinking condition. Actual prompt lengths were ~3,743–3,776 (4K target) through 130,719–130,752 (128K target), not exactly the target label. This experiment changed filler, fragment positions, output budget and prompt/score protocol relative to the first matrix; it cannot isolate the cause of the improvement.


## Server command template (local benchmark only)

```sh
llama-server -m /path/to/first-shard.gguf --alias benchmark-model \
  --host 127.0.0.1 --port 8080 -ngl 999 \
  -ot per_layer_token_embd=CPU -c 65536 -np 1 -fa on \
  -ctk q8_0 -ctv q8_0 -b 512 -ub 256 -t 8 \
  --jinja --cache-ram 0
```

Use a free loopback port; use the actual available CPU count capped at eight. For the MTP condition add `--spec-type draft-mtp --spec-draft-n-max 2`. For the Q4_K_XL/Q5_K_XL selected screening profiles, use the recorded context and CPU MoE layer count, subject to pinned-engine flag support. Do not expose this benchmark server publicly; benchmark logs reported no API authentication. For any later deployment, separately establish access control and check hosting terms. No remote-access setup is supplied here.

## Evaluation replay

Use EvalPlus 0.3.1, the two recorded dataset releases, and selected IDs in the manifest. One completion per ID, same prompt and model options as above. Store output as `task_id` plus `solution` JSONL. Existing generated samples include original raw text and sanitized solution. Inspect samples and upstream terms before sharing; for evaluation, use an isolated disposable execution environment without credentials, host mounts or unrestricted networking. If the evaluator expects complete dataset files, preserve the selected IDs and exclude nonselected placeholders from scoring. The analysis script reads recorded statuses rather than executing samples.

## Verification checklist

- Record `nvidia-smi`, GPU name, total/free MiB, driver, CUDA version, RAM, engine `--version`, Git commit and model shard checksums before each run.
- Preserve raw wall times, engine prefill/decode timings, actual input/output token counts, draft acceptance counts, all failures and reserve snapshots. Never impute zero throughput for OOM.
- Repeat each fixed-condition performance run, randomize or balance order, distinguish cold and warm cache, avoid mixing context and offload in a quantization-only claim.
- Preserve the original strict and post-hoc scores. Recompute paired EvalPlus results using exact task IDs, not aggregate percentages.
- Author attribution and original code/research licenses are recorded. Model revision verification is documented in data/model_provenance.json.

## References and evidence

- EvalPlus project and evaluation documentation: https://github.com/evalplus/evalplus ; https://evalplus.github.io/ (consulted for benchmark definition; scores are local, not copied from the public leaderboard).
- Dataset releases: https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10 and https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0 (as recorded in generation log).
- llama.cpp engine commit: https://github.com/ggml-org/llama.cpp/commit/467be7e230bcba3ba9464fd6b3e594b3c6ed1beb ; current speculative decoding documentation: https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md ; server documentation: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md .
- GGUF repository as reported in local logs: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF ; revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` (verified through the Hugging Face revision API on December 14, 2026).
- Primary experimental evidence: supplied tournament console transcript; coding-generation ZIP; final EvalPlus ZIP; context matrix ZIP and console log; follow-up reasoning ZIP. SHA-256 identifiers in `data/source_checksums.json`. Raw server logs retained by study owner; public data has runtime paths, standalone reasoning traces, and raw server logs removed. Source records, not a new inference rerun, underlie the figures. No private account balance or personal machine identifiers are included.


## Data Availability

All numerical benchmark results, task-level evaluation outcomes,
context experiments, reasoning results and analysis scripts are
included in this repository.

The 200 generated coding samples are retained privately by the
author and are not included in the public release.

The public audit reproduces the recorded statistical analysis
without executing model-generated code.

Original inference notebooks and model weights are not distributed.
