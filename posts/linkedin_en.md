# LinkedIn — English

I completed an empirical LLM inference study on a single NVIDIA L4 (24 GB nominal), focused on practical trade-offs rather than peak tokens per second.

Using Qwen4-35B-A3B GGUF and llama.cpp CUDA, I evaluated four quantization profiles, 200 generated code solutions on a paired 100-task EvalPlus subset, 40 context/KV-cache configurations, and 108 follow-up reasoning requests.

Key findings:
• IQ3 and IQ4 scored 84% and 86% on the selected extended coding tests, with no significant paired difference detected (p=0.625).
• IQ3 retained approximately 3 GiB more GPU memory in the selected screening configurations, at similar measured decode medians (~72 tokens/s).
• IQ3 completed a 256K allocated context, with 246,524 actual retrieval input tokens. All 81 markers were recovered across the completed context tests.
• Retrieval and reasoning are different: the initial strict reasoning gate failed in all 27 completed configurations. Follow-up numeric tests were successful, but used only three repeated task types.

The project includes task-level data, a full configuration matrix, a technical report, and scripts to regenerate the analysis. It is an exploratory single-GPU study, not a general reasoning claim or official full-dataset leaderboard.

Report, data and graphics: https://github.com/tuncaycelikkanat/qwen4-inference-benchmarks

I'm interested in reproducing the results across additional hardware and more diverse software-engineering tasks.

#LLM #MachineLearning #AIResearch #Inference #OpenSource #Benchmarking

Image: `10_social_summary.png` (alternative: `03_evalplus_accuracy.png`).
