# vLLM vs SGLang Benchmark

A Colab notebook that serves **Qwen2.5-1.5B-Instruct** on vLLM and SGLang, one engine at a time, with matched settings, and compares them under the same load.

## What it does

- Installs each engine in its own `uv` venv and records the exact versions in `env.json`.
- Starts both engines with the same settings: FlashInfer attention, 0.6 memory share, 128 max running requests, chunk size 2048, decode-only CUDA graphs up to batch 64, and a 4096-token context.
- Runs one engine-neutral load generator (`bench.py`) against both. It sends random 1024-in / 256-out prompts at Poisson arrival rates of 1, 2, 4, 8, 16 and 32 req/s, plus unlimited (`inf`), with 3 seeds. The prefix cache is flushed before each run.
- Reports TTFT P99, TPOT P99, ITL max, throughput, goodput and the % of requests meeting the SLO (TTFT ≤ 500 ms, TPOT ≤ 50 ms), each with a 95% confidence interval.

## Usage

1. Open `vLLM_vs_SGLang_Benchmark.ipynb` in Colab with a GPU runtime.
2. Adjust the **Configurations** cell if needed (model, versions, rates, seeds, SLOs).
3. Run all cells. The smoke test checks both engines before the full sweep starts.

Results are written to `/content/results/<run_id>/`: `summary.csv`, `all_runs.csv`, `plots.png`, logs and `run_log.jsonl`. Set `SYNC_TO_HF = True` to back them up to a private Hugging Face dataset, and set `RESUME_RUN_ID` to resume a run after the VM is lost.

## Sample result (NVIDIA L4, vLLM 0.36.0 vs SGLang 1.0.1)

| | vLLM | SGLang |
|---|---|---|
| Peak goodput (req/s) | 4.05 ± 0.27 | 4.04 ± 0.28 |
| Saturation throughput (tok/s) | 1952 ± 13 | 1850 ± 34 |
| Highest rate with ≥ 90% meeting SLO | 4 | 4 |

**Verdict:** the two engines tie on peak goodput, and vLLM wins on saturation throughput. This result holds only for this model, kernel, GPU and these versions.
