"""
Experiment: Scalability comparison — RoBERTa / DistilBERT / TinyBERT vs MiniLM+CEFR-J.

Simulates increasing concurrent users and measures how resource usage scales
for each approach. Intended to inform which method is viable as a core web service.

Models tested:
    RoBERTa     roberta-base                      (12L, 125M params)
    DistilBERT  distilbert-base-uncased            (6L,  66M params)
    TinyBERT    google/bert_uncased_L-2_H-128_A-2  (2L,   4M params)
    MiniLM+CEFR-J  slot_filler.py (non-LLM lookup)

Metrics collected per concurrency level:
    avg_latency_ms   — average time per request
    peak_memory_mb   — peak RSS memory of the process
    throughput_rps   — requests completed per second
    avg_cpu_pct      — average CPU utilisation
    gpu_mem_mb       — peak GPU memory usage (if NVIDIA GPU available)
    avg_gpu_pct      — average GPU utilisation % (if NVIDIA GPU available)

Output:
    experiments/resource_comparison.png
    experiments/resource_comparison.csv

Usage:
    conda run -n ednoda python experiments/load_test_comparison.py
    conda run -n ednoda python experiments/load_test_comparison.py --max-users 1000
"""

import sys
import time
import argparse
import threading
import statistics
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import psutil
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# GPU monitoring (optional — degrades gracefully)
try:
    import pynvml

    pynvml.nvmlInit()
    _GPU_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    HAS_GPU = True
    print(f"GPU detected: {pynvml.nvmlDeviceGetName(_GPU_HANDLE)}")
except Exception:
    HAS_GPU = False
    _GPU_HANDLE = None

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "modeling"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

# Fixed test sentences — mix of noun / adj / adv slots
TEST_SENTENCES = [
    "Do you like baseball?",
    "She is eating an apple.",
    "He runs very quickly.",
    "The tall girl is my friend.",
    "Can you play the piano?",
    "I go to school every day.",
    "She studies hard at night.",
    "Do you want some coffee?",
    "He is reading a book.",
    "They play football together.",
]

# ---------------------------------------------------------------------------
# BERT model configs
# ---------------------------------------------------------------------------

BERT_MODELS = {
    "RoBERTa": {
        "model_id": "roberta-base",
        "mask_token": "<mask>",
    },
    "DistilBERT": {
        "model_id": "distilbert-base-uncased",
        "mask_token": "[MASK]",
    },
    "TinyBERT": {
        "model_id": "google/bert_uncased_L-2_H-128_A-2",
        "mask_token": "[MASK]",
    },
}

OUTPUT_PNG = REPO_ROOT / "experiments" / "resource_comparison.png"
OUTPUT_CSV = REPO_ROOT / "experiments" / "resource_comparison.csv"

# ---------------------------------------------------------------------------
# Resource monitor
# ---------------------------------------------------------------------------


class ResourceMonitor:
    def __init__(self, interval: float = 0.05):
        self._proc = psutil.Process()
        self._interval = interval
        self._running = False
        self._thread = None
        self.mem_samples: list[float] = []
        self.cpu_samples: list[float] = []
        self.gpu_mem_samples: list[float] = []
        self.gpu_util_samples: list[float] = []

    def start(self):
        self._running = True
        self._proc.cpu_percent()
        self.mem_samples.clear()
        self.cpu_samples.clear()
        self.gpu_mem_samples.clear()
        self.gpu_util_samples.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join()

    def _run(self):
        while self._running:
            self.mem_samples.append(self._proc.memory_info().rss / 1024 / 1024)
            self.cpu_samples.append(self._proc.cpu_percent())
            if HAS_GPU:
                try:
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(_GPU_HANDLE)
                    util = pynvml.nvmlDeviceGetUtilizationRates(_GPU_HANDLE)
                    self.gpu_mem_samples.append(mem_info.used / 1024 / 1024)
                    self.gpu_util_samples.append(util.gpu)
                except Exception:
                    pass
            time.sleep(self._interval)

    @property
    def peak_memory_mb(self) -> float:
        return max(self.mem_samples) if self.mem_samples else 0.0

    @property
    def avg_cpu_pct(self) -> float:
        return statistics.mean(self.cpu_samples) if self.cpu_samples else 0.0

    @property
    def peak_gpu_mem_mb(self) -> float:
        return max(self.gpu_mem_samples) if self.gpu_mem_samples else 0.0

    @property
    def avg_gpu_pct(self) -> float:
        return statistics.mean(self.gpu_util_samples) if self.gpu_util_samples else 0.0


# ---------------------------------------------------------------------------
# Approach factories
# ---------------------------------------------------------------------------

_bert_pipelines: dict[str, object] = {}


def _get_bert_pipeline(label: str):
    if label not in _bert_pipelines:
        from transformers import pipeline

        cfg = BERT_MODELS[label]
        print(f"  Loading {label} ({cfg['model_id']})...")
        _bert_pipelines[label] = pipeline(
            "fill-mask", model=cfg["model_id"], device="cuda"
        )
    return _bert_pipelines[label]


def _make_bert_runner(label: str):
    """Return a callable that runs one fill-mask request and returns latency (ms)."""
    cfg = BERT_MODELS[label]
    mask = cfg["mask_token"]

    def _run(sentence: str) -> float:
        from slot_filler import find_slots

        pipe = _bert_pipelines[label]
        slots = find_slots(sentence)
        if not slots:
            return 0.0
        token, _ = slots[0]
        masked = sentence[: token.idx] + mask + sentence[token.idx + len(token.text) :]
        t0 = time.perf_counter()
        pipe(masked, top_k=10)
        return (time.perf_counter() - t0) * 1000

    return _run


def _run_script(sentence: str) -> float:
    from slot_filler import fill_slots

    t0 = time.perf_counter()
    fill_slots(sentence, difficulty="A1", top_k=5)
    return (time.perf_counter() - t0) * 1000


# ---------------------------------------------------------------------------
# Per-model warmup & cleanup  (ensures isolated memory measurement)
# ---------------------------------------------------------------------------


def _warmup_common():
    """Load shared dependencies (spaCy NLP) once — used by all approaches."""
    from slot_filler import find_slots

    find_slots(TEST_SENTENCES[0])  # triggers spaCy load
    print("  spaCy NLP ready")


def _warmup_bert(label: str):
    """Load and warmup a single BERT pipeline."""
    _get_bert_pipeline(label)
    runner = _make_bert_runner(label)
    runner(TEST_SENTENCES[0])
    print(f"  {label} ready")


def _warmup_script():
    """Load and warmup the MiniLM+CEFR-J approach."""
    from slot_filler import fill_slots, _load_vocab, _get_model

    _load_vocab()
    _get_model()
    fill_slots(TEST_SENTENCES[0], difficulty="A1", top_k=5)
    print("  MiniLM+CEFR-J ready")


def _cleanup_bert(label: str):
    """Unload a BERT pipeline and free GPU/CPU memory."""
    import gc
    import torch

    if label in _bert_pipelines:
        del _bert_pipelines[label]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  {label} unloaded, GPU cache cleared")


def _cleanup_script():
    """Unload MiniLM model and free GPU/CPU memory."""
    import gc
    import torch
    import slot_filler as sf

    if sf._model is not None:
        del sf._model
        sf._model = None
    sf._embed_word.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("  MiniLM+CEFR-J unloaded, GPU cache cleared")


# ---------------------------------------------------------------------------
# Load test
# ---------------------------------------------------------------------------


def run_load_test(
    approach_fn,
    label: str,
    concurrency_levels: list[int],
) -> list[dict]:
    results = []
    for n_users in concurrency_levels:
        tasks = [TEST_SENTENCES[i % len(TEST_SENTENCES)] for i in range(n_users)]

        monitor = ResourceMonitor()
        monitor.start()
        wall_start = time.perf_counter()

        latencies = []
        with ThreadPoolExecutor(max_workers=n_users) as pool:
            futures = [pool.submit(approach_fn, s) for s in tasks]
            for f in as_completed(futures):
                latencies.append(f.result())

        wall_elapsed = time.perf_counter() - wall_start
        monitor.stop()

        avg_lat = statistics.mean(latencies)
        throughput = n_users / wall_elapsed

        row = {
            "approach": label,
            "n_users": n_users,
            "avg_latency_ms": round(avg_lat, 1),
            "peak_memory_mb": round(monitor.peak_memory_mb, 1),
            "throughput_rps": round(throughput, 2),
            "avg_cpu_pct": round(monitor.avg_cpu_pct, 1),
        }
        if HAS_GPU:
            row["gpu_mem_mb"] = round(monitor.peak_gpu_mem_mb, 1)
            row["avg_gpu_pct"] = round(monitor.avg_gpu_pct, 1)
        results.append(row)

        gpu_str = ""
        if HAS_GPU:
            gpu_str = (
                f" | gpu_mem={monitor.peak_gpu_mem_mb:>7.1f}MB"
                f" | gpu={monitor.avg_gpu_pct:>5.1f}%"
            )
        print(
            f"  [{label:<16}] users={n_users:>4} | "
            f"latency={avg_lat:>7.1f}ms | "
            f"mem={monitor.peak_memory_mb:>6.1f}MB | "
            f"rps={throughput:>6.2f} | "
            f"cpu={monitor.avg_cpu_pct:>5.1f}%"
            f"{gpu_str}"
        )

    return results


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

COLORS = {
    "RoBERTa": "#e05c5c",
    "DistilBERT": "#e09a2f",
    "TinyBERT": "#5cb85c",
    "MiniLM+CEFR-J": "#5b8cdb",
}
MARKERS = {
    "RoBERTa": "o",
    "DistilBERT": "^",
    "TinyBERT": "D",
    "MiniLM+CEFR-J": "s",
}


def plot_results(df: pd.DataFrame, output_path: Path):
    approaches = df["approach"].unique()

    if HAS_GPU and "gpu_mem_mb" in df.columns:
        fig, axes = plt.subplots(3, 2, figsize=(13, 14))
        fig.suptitle(
            "Slot Filling Scalability: BERT Variants vs MiniLM+CEFR-J",
            fontsize=14,
            fontweight="bold",
            y=1.01,
        )
        panels = [
            ("avg_latency_ms", "Avg Latency (ms)", axes[0, 0]),
            ("peak_memory_mb", "Peak Memory (MB)", axes[0, 1]),
            ("throughput_rps", "Throughput (req/s)", axes[1, 0]),
            ("avg_cpu_pct", "Avg CPU Usage (%)", axes[1, 1]),
            ("gpu_mem_mb", "Peak GPU Memory (MB)", axes[2, 0]),
            ("avg_gpu_pct", "Avg GPU Usage (%)", axes[2, 1]),
        ]
    else:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(
            "Slot Filling Scalability: BERT Variants vs MiniLM+CEFR-J",
            fontsize=14,
            fontweight="bold",
            y=1.01,
        )
        panels = [
            ("avg_latency_ms", "Avg Latency (ms)", axes[0, 0]),
            ("peak_memory_mb", "Peak Memory (MB)", axes[0, 1]),
            ("throughput_rps", "Throughput (req/s)", axes[1, 0]),
            ("avg_cpu_pct", "Avg CPU Usage (%)", axes[1, 1]),
        ]

    for col, ylabel, ax in panels:
        for approach in approaches:
            sub = df[df["approach"] == approach].sort_values("n_users")
            ax.plot(
                sub["n_users"],
                sub[col],
                label=approach,
                color=COLORS.get(approach, "gray"),
                marker=MARKERS.get(approach, "o"),
                linewidth=2,
                markersize=6,
            )
        ax.set_xlabel("Concurrent Users")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(sorted(df["n_users"].unique()))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nChart saved: {output_path}")


# ---------------------------------------------------------------------------
# Worker — runs a single model in an isolated subprocess
# ---------------------------------------------------------------------------


def _worker(model_label: str, levels: list[int], output_csv: str):
    """Load one model, run its load test, write results CSV, then exit."""
    print(f"\n=== [{model_label}] Warming up ===")
    _warmup_common()

    if model_label in BERT_MODELS:
        _warmup_bert(model_label)
        runner = _make_bert_runner(model_label)
    else:
        _warmup_script()
        runner = _run_script

    print(f"\n=== [{model_label}] Running load test ===")
    rows = run_load_test(runner, model_label, levels)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"  Results written to {output_csv}")


# ---------------------------------------------------------------------------
# Orchestrator — spawns one subprocess per model for memory isolation
# ---------------------------------------------------------------------------


def main(max_users: int):
    import subprocess
    import tempfile
    import os

    all_levels = [1, 2, 4, 8, 16, 32, 64, 100, 200, 500]
    levels = [u for u in all_levels if u <= max_users]
    levels_str = ",".join(map(str, levels))

    models = list(BERT_MODELS.keys()) + ["MiniLM+CEFR-J"]
    script_path = str(Path(__file__).resolve())

    print("=" * 65)
    print("  Slot Filling Scalability Load Test  (subprocess isolation)")
    print("=" * 65)
    print(f"  Models : {', '.join(models)}")
    print(f"  Levels : {levels}")
    print(f"  GPU    : {'yes' if HAS_GPU else 'no'}")
    print("=" * 65)

    all_dfs: list[pd.DataFrame] = []

    for model in models:
        # Create a temp file for this model's results
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".csv", prefix=f"lt_{model}_")
        os.close(tmp_fd)

        cmd = [
            sys.executable,
            script_path,
            "--_worker",
            model,
            "--_levels",
            levels_str,
            "--_output",
            tmp_path,
        ]

        print(f"\n{'─' * 65}")
        print(f"  Launching subprocess for: {model}")
        print(f"{'─' * 65}")

        result = subprocess.run(cmd)

        if result.returncode != 0:
            print(f"  ERROR: {model} subprocess exited with code {result.returncode}")
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            continue

        try:
            df = pd.read_csv(tmp_path)
            all_dfs.append(df)
        except Exception as e:
            print(f"  ERROR reading results for {model}: {e}")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    if not all_dfs:
        print("No results collected. Exiting.")
        return

    df = pd.concat(all_dfs, ignore_index=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nRaw data saved: {OUTPUT_CSV}")

    print("\n=== Summary ===")
    print(df.to_string(index=False))

    plot_results(df, OUTPUT_PNG)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load test: BERT variants vs MiniLM+CEFR-J scalability"
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=1000,
        help="Maximum concurrent users to simulate (default: 1000)",
    )
    # Internal arguments used by subprocess workers (not user-facing)
    parser.add_argument("--_worker", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_levels", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_output", type=str, default=None, help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args._worker:
        # Worker mode: run a single model and write results
        worker_levels = list(map(int, args._levels.split(",")))
        _worker(args._worker, worker_levels, args._output)
    else:
        # Orchestrator mode: spawn subprocesses for each model
        main(max_users=args.max_users)
