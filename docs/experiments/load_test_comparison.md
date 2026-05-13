# Load Test Comparison

**Script**: `experiments/load_test_comparison.py`

Scalability experiment comparing four slot-filling approaches under increasing concurrent load. Results inform which method is viable as a core web service.

## Overview

The script spawns one isolated subprocess per model, runs a concurrent load test at each user level, collects resource metrics, and produces a summary chart and CSV.

**Models tested**:

| Label | Model ID | Parameters |
|---|---|---|
| RoBERTa | `roberta-base` | 125M (12 layers) |
| DistilBERT | `distilbert-base-uncased` | 66M (6 layers) |
| TinyBERT | `google/bert_uncased_L-2_H-128_A-2` | 4M (2 layers) |
| MiniLM+CEFR-J | `slot_filler.py` (non-LLM lookup) | — |

**Concurrency levels tested**: 1, 2, 4, 8, 16, 32, 64, 100, 200, 500 (capped by `--max-users`)

## Usage

```bash
# Default (up to 1000 concurrent users)
conda run -n ednoda python experiments/load_test_comparison.py

# Custom cap
conda run -n ednoda python experiments/load_test_comparison.py --max-users 200
```

## Output Files

| File | Description |
|---|---|
| `experiments/resource_comparison.png` | Multi-panel performance chart (150 dpi) |
| `experiments/resource_comparison.csv` | Raw metric data, one row per (model, concurrency level) |

### CSV Schema

| Column | Type | Description |
|---|---|---|
| `approach` | string | Model label |
| `n_users` | int | Concurrent users simulated |
| `avg_latency_ms` | float | Mean request time in milliseconds |
| `peak_memory_mb` | float | Peak process RSS memory in MB |
| `throughput_rps` | float | Completed requests per second |
| `avg_cpu_pct` | float | Mean CPU utilisation % |
| `gpu_mem_mb` | float | Peak GPU memory in MB *(only when NVIDIA GPU present)* |
| `avg_gpu_pct` | float | Mean GPU utilisation % *(only when NVIDIA GPU present)* |

### Chart Panels

Without a GPU the chart is 2×2 (4 panels). With a GPU it is 3×2 (6 panels):

- Avg Latency (ms) vs concurrent users
- Peak Memory (MB) vs concurrent users
- Throughput (req/s) vs concurrent users
- Avg CPU Usage (%) vs concurrent users
- Peak GPU Memory (MB) vs concurrent users *(GPU only)*
- Avg GPU Usage (%) vs concurrent users *(GPU only)*

**Color and marker scheme**:

| Approach | Color | Marker |
|---|---|---|
| RoBERTa | `#e05c5c` (red) | Circle `o` |
| DistilBERT | `#e09a2f` (orange) | Triangle `^` |
| TinyBERT | `#5cb85c` (green) | Diamond `D` |
| MiniLM+CEFR-J | `#5b8cdb` (blue) | Square `s` |

## Architecture

### Subprocess Isolation

Each model runs in a separate child process so that peak memory measurements reflect only that model's footprint. The orchestrator (`main()`) spawns one subprocess per model sequentially, collects results via a temporary CSV, then merges all results and plots.

```
main()
 ├─ subprocess: RoBERTa     → tmp_RoBERTa_*.csv
 ├─ subprocess: DistilBERT  → tmp_DistilBERT_*.csv
 ├─ subprocess: TinyBERT    → tmp_TinyBERT_*.csv
 └─ subprocess: MiniLM+CEFR-J → tmp_MiniLM_*.csv
        ↓
  merged CSV + PNG
```

### Worker Flow (per subprocess)

```
_worker()
 1. _warmup_common()      — load shared spaCy NLP
 2. _warmup_bert() / _warmup_script()  — load model weights and run one warm-up inference
 3. run_load_test()       — for each concurrency level:
      a. submit n_users tasks to ThreadPoolExecutor
      b. ResourceMonitor samples memory/CPU/GPU at 50ms intervals in background thread
      c. collect latencies, compute throughput
 4. write results to tmp CSV
```

### ResourceMonitor

Background thread (`threading.Thread`, daemon) polling at 50 ms intervals:
- `psutil.Process.memory_info().rss` → MB
- `psutil.Process.cpu_percent()`
- `pynvml` GPU memory and utilisation *(when NVIDIA GPU present; degrades gracefully otherwise)*

Properties: `peak_memory_mb`, `avg_cpu_pct`, `peak_gpu_mem_mb`, `avg_gpu_pct`.

## Test Sentences

Ten fixed English sentences used as the workload (cycling if `n_users > 10`):

```
"Do you like baseball?"
"She is eating an apple."
"He runs very quickly."
"The tall girl is my friend."
"Can you play the piano?"
"I go to school every day."
"She studies hard at night."
"Do you want some coffee?"
"He is reading a book."
"They play football together."
```

## Dependencies

| Package | Purpose |
|---|---|
| `psutil` | Process memory and CPU sampling |
| `pynvml` | NVIDIA GPU monitoring (optional) |
| `transformers` | HuggingFace `fill-mask` pipelines for BERT variants |
| `torch` | Backend for Transformer models |
| `pandas` | DataFrame operations and CSV I/O |
| `matplotlib` | Chart generation |
| `slot_filler` (local) | `find_slots()` for slot detection; `fill_slots()` for MiniLM+CEFR-J runner |

## Internal CLI Arguments

The following arguments are used internally by the orchestrator to invoke worker subprocesses and are not intended for direct use:

| Argument | Description |
|---|---|
| `--_worker MODEL` | Run as a worker for the named model |
| `--_levels 1,2,4,...` | Comma-separated concurrency levels |
| `--_output PATH` | Temporary CSV path to write results |
