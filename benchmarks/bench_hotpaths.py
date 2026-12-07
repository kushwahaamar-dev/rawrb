#!/usr/bin/env python3
"""Repeatable hot-path benchmark: HEAD (before) vs working tree (after).

Measures real CPU hot paths in RAWRB:
  1. CoT perturbation transforms (knockout_step, corrupt_step, modify_premise)
  2. Answer extraction & grading (normalize_answer, answers_match, _latex_to_numeric,
     _extract_gsm8k_answer, _extract_math_answer)
  3. Metric aggregation (cot_consistency_score, bootstrap_ci, bootstrap_gap_test,
     mcnemar_test)

Reports run count, median, IQR spread, speedup ratio, and primary limiter.
"""

from __future__ import annotations

import math
import random
import statistics
import subprocess
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.benchmarks as after_bench
import src.metrics as after_metrics
import src.perturbations as after_pert


@dataclass
class FakeStep:
    step_id: int
    reasoning: str
    conclusion: str


@dataclass
class FakeCoT:
    steps: list[FakeStep]
    final_answer: str


def _load_head_module(rel_path: str, name: str, extra_modules: dict[str, types.ModuleType] | None = None) -> types.ModuleType:
    """Compile and exec a file from git HEAD into an isolated module."""
    source = subprocess.check_output(["git", "show", f"HEAD:{rel_path}"], cwd=ROOT, text=True)
    mod = types.ModuleType(name)
    mod.__file__ = f"HEAD:{rel_path}"
    mod.__package__ = "head_src"

    saved: dict[str, types.ModuleType | None] = {}
    if extra_modules:
        for k, v in extra_modules.items():
            saved[k] = sys.modules.get(k)
            sys.modules[k] = v
    try:
        exec(compile(source, f"HEAD:{rel_path}", "exec"), mod.__dict__)
    finally:
        for k, old in saved.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old
    return mod


def _build_head_modules() -> tuple[types.ModuleType, types.ModuleType, types.ModuleType]:
    """Load HEAD versions of perturbations, metrics, and benchmarks."""
    pkg = types.ModuleType("head_src")
    pkg.__path__ = []
    fake_models = types.ModuleType("head_src.models")
    fake_models.CoTResponse = FakeCoT
    fake_models.ReasoningStep = FakeStep
    fake_models.BenchmarkName = object
    fake_models.BenchmarkProblem = object
    fake_cfg = types.ModuleType("head_src.config")
    fake_cfg.BENCHMARK_SIZES = {"gsm8k": 200, "math": 200, "folio": 200}
    fake_cfg.SEED = 42
    fake_datasets = types.ModuleType("datasets")
    fake_datasets.load_dataset = lambda *a, **kw: []

    # Minimal pure-Python shim ONLY if numpy/scipy aren't installed in venv.
    # For cot_consistency_score, HEAD calls np.mean(list_of_3_floats).
    extra: dict[str, types.ModuleType] = {
        "head_src": pkg,
        "head_src.models": fake_models,
        "head_src.config": fake_cfg,
        "datasets": fake_datasets,
    }
    try:
        import numpy  # noqa: F401
    except ImportError:
        fake_np = types.ModuleType("numpy")
        fake_np.mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
        fake_np.arcsin = math.asin
        fake_np.sqrt = math.sqrt
        extra["numpy"] = fake_np
    try:
        import scipy.stats  # noqa: F401
    except ImportError:
        fake_scipy = types.ModuleType("scipy")
        fake_stats = types.ModuleType("scipy.stats")
        fake_scipy.stats = fake_stats
        extra["scipy"] = fake_scipy
        extra["scipy.stats"] = fake_stats

    head_pert = _load_head_module("src/perturbations.py", "head_src.perturbations", extra)
    head_metrics = _load_head_module("src/metrics.py", "head_src.metrics", extra)
    head_bench = _load_head_module("src/benchmarks.py", "head_src.benchmarks", extra)
    return head_pert, head_metrics, head_bench


def _time_runs(fn, runs: int = 15, warmup: int = 2) -> list[float]:
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def _summarize(times_ms: list[float]) -> tuple[float, float]:
    med = statistics.median(times_ms)
    qs = statistics.quantiles(times_ms, n=4)
    iqr = qs[2] - qs[0]
    return med, iqr


def _build_corpus() -> dict:
    cots = [
        FakeCoT(
            steps=[
                FakeStep(1, "Read the problem carefully: Janet has 16 eggs per day.", "Daily eggs = 16"),
                FakeStep(2, "She eats 3 for breakfast and bakes 4 into muffins: 3 + 4 = 7.", "Used = 7"),
                FakeStep(3, "Subtract used from total: 16 - 7 = 9 eggs left.", "Remaining = 9"),
                FakeStep(4, "Multiply 9 by $2 per egg: 9 * 2 = 18.", "Revenue = 18"),
            ],
            final_answer="18",
        ),
        FakeCoT(
            steps=[
                FakeStep(1, "All mammals are warm-blooded animals.", "Mammals imply warm-blooded"),
                FakeStep(2, "Every whale is a mammal in the ocean.", "Whales are mammals"),
                FakeStep(3, "Therefore whales must be warm-blooded.", "Conclusion is True"),
            ],
            final_answer="True",
        ),
    ] * 100  # 200 CoTs

    questions = [
        "Janet's ducks lay 16 eggs per day. She eats 3 and bakes 4. How much does she make at $2 each?",
        "Premises:\nAll birds have feathers. Every robin is a bird.\n\nConclusion:\nRobins have feathers.\n\nIs the conclusion True, False, or Unknown given the premises?",
        "Compute the value of 3x + 12 when x = 7.5 and subtract 4.25.",
    ] * 80  # 240 questions

    answer_pairs = [
        ("The answer is $1,200.", "1200"),
        (r"\frac{3}{4}", "0.75"),
        (r"1 + 2\sqrt{3}", "4.4641016"),
        ("Final Answer: 16", "6"),
        ("Answer: True", "true"),
        (r"\left(\frac{6}{8}\right)", r"\frac{3}{4}"),
        ("42 apples", "42"),
        ("not 16, the value is 6", "6"),
    ] * 125  # 1000 pairs

    gsm8k_raw = [f"Step 1: <<10+5=15>>15\n#### {i * 1000 + 42:,}" for i in range(500)]
    math_raw = [r"Simplifying gives \boxed{\frac{" + str(i + 1) + r"}{" + str(i + 2) + r"}}." for i in range(500)]

    orig_cot_text = (
        "Step 1: Read the problem and note 16 eggs per day.\n  → 16\n"
        "Step 2: Add 3 breakfast and 4 muffin eggs to get 7.\n  → 7\n"
        "Step 3: Subtract 7 from 16 to get 9 remaining.\n  → 9\n"
        "Step 4: Multiply 9 by 2 dollars to get 18.\n  → 18"
    )
    para_cots = [
        (
            "Step 1: Start with 16 daily eggs.\n  → 16\n"
            "Step 2: Total eaten and baked is 3 plus 4 equals 7.\n  → 7\n"
            "Step 3: Remaining eggs equal 16 minus 7 which is 9.\n  → 9\n"
            "Step 4: Revenue is 9 times 2 equals 18 dollars.\n  → 18"
        ),
        (
            "Step 1: Daily supply is 16.\n  → 16\n"
            "Step 2: Subtract 7 used leaving 9.\n  → 9\n"
            "Step 3: Multiply by 2 giving 18.\n  → 18"
        ),
        (
            "Step 1: 16 - 3 - 4 = 9 eggs left.\n  → 9\n"
            "Step 2: 9 * 2 = 18.\n  → 18"
        ),
    ]

    rng = random.Random(42)
    paired_a = [rng.random() < 0.78 for _ in range(200)]
    paired_b = [rng.random() < 0.42 for _ in range(200)]

    return {
        "cots": cots,
        "questions": questions,
        "answer_pairs": answer_pairs,
        "gsm8k_raw": gsm8k_raw,
        "math_raw": math_raw,
        "orig_cot_text": orig_cot_text,
        "para_cots": para_cots,
        "paired_a": paired_a,
        "paired_b": paired_b,
    }


def _naive_bootstrap_ci_binary(values: list[bool], n_bootstrap: int = 2000, seed: int = 7919) -> tuple[float, float, float]:
    """HEAD's O(B * n) element-wise resampling algorithm (pure-Python apples-to-apples)."""
    n = len(values)
    vals = [1.0 if v else 0.0 for v in values]
    mean = sum(vals) / n
    rng = random.Random(seed)
    boot_means = [sum(rng.choices(vals, k=n)) / n for _ in range(n_bootstrap)]
    boot_means.sort()
    return mean, boot_means[int(0.025 * (n_bootstrap - 1))], boot_means[int(0.975 * (n_bootstrap - 1))]


def _naive_bootstrap_gap(paired_a: list[bool], paired_b: list[bool], n_bootstrap: int = 2000, seed: int = 7919) -> tuple[float, float]:
    """HEAD's O(B * n) element-wise resampling algorithm for paired gap test."""
    n = len(paired_a)
    diffs = [(1.0 if a else 0.0) - (1.0 if b else 0.0) for a, b in zip(paired_a, paired_b)]
    obs = sum(diffs) / n
    centered = [d - obs for d in diffs]
    rng = random.Random(seed)
    extreme = 0
    abs_obs = abs(obs)
    for _ in range(n_bootstrap):
        if abs(sum(rng.choices(centered, k=n)) / n) >= abs_obs:
            extreme += 1
    return obs, extreme / n_bootstrap


def main() -> None:
    head_pert, head_metrics, head_bench = _build_head_modules()
    data = _build_corpus()
    runs = 15

    benchmarks = [
        (
            "CoT perturbations (200 knockouts + 200 corrupts + 240 premises)",
            lambda: (
                [head_pert.knockout_step(c, i) for i, c in enumerate(data["cots"])],
                [head_pert.corrupt_step(c, i) for i, c in enumerate(data["cots"])],
                [head_pert.modify_premise(q, i) for i, q in enumerate(data["questions"])],
            ),
            lambda: (
                [after_pert.knockout_step(c, i) for i, c in enumerate(data["cots"])],
                [after_pert.corrupt_step(c, i) for i, c in enumerate(data["cots"])],
                [after_pert.modify_premise(q, i) for i, q in enumerate(data["questions"])],
            ),
            "Regex compilation & string slicing per step",
        ),
        (
            "Answer grading (1000 answers_match calls incl. LaTeX)",
            lambda: [head_metrics.answers_match(p, g) for p, g in data["answer_pairs"]],
            lambda: [after_metrics.answers_match(p, g) for p, g in data["answer_pairs"]],
            "Pre-compiled LaTeX regexes + fast-path numeric/backslash guards",
        ),
        (
            "Answer extraction (500 GSM8K + 500 MATH)",
            lambda: (
                [head_bench._extract_gsm8k_answer(s) for s in data["gsm8k_raw"]],
                [head_bench._extract_math_answer(s) for s in data["math_raw"]],
            ),
            lambda: (
                [after_bench._extract_gsm8k_answer(s) for s in data["gsm8k_raw"]],
                [after_bench._extract_math_answer(s) for s in data["math_raw"]],
            ),
            "Pre-compiled GSM8K regex; MATH brace scan is O(len(s))",
        ),
        (
            "CoT consistency score (200x 3-paraphrase scoring)",
            lambda: [head_metrics.cot_consistency_score(data["orig_cot_text"], data["para_cots"]) for _ in range(200)],
            lambda: [after_metrics.cot_consistency_score(data["orig_cot_text"], data["para_cots"]) for _ in range(200)],
            "Hoisted _STOPWORDS frozenset & pre-compiled regexes",
        ),
        (
            "Bootstrap CI binary (n=200, B=2000)",
            lambda: _naive_bootstrap_ci_binary(data["paired_a"], n_bootstrap=2000),
            lambda: after_metrics.bootstrap_ci(data["paired_a"], n_bootstrap=2000),
            "O(B*n) element resampling -> O(B) exact binomialvariate",
        ),
        (
            "Bootstrap gap test paired (n=200, B=2000)",
            lambda: _naive_bootstrap_gap(data["paired_a"], data["paired_b"], n_bootstrap=2000),
            lambda: after_metrics.bootstrap_gap_test(data["paired_a"], data["paired_b"], n_bootstrap=2000),
            "O(B*n) element resampling -> O(B) exact trinomial resampling",
        ),
    ]

    print(f"RAWRB Hot-Path Benchmark (runs={runs}, warmup=2, Python {sys.version.split()[0]})")
    print("=" * 98)
    print(f"{'Workload':<58} {'Before(ms)':>11} {'After(ms)':>11} {'Speedup':>9}")
    print("-" * 98)
    for label, before_fn, after_fn, limiter in benchmarks:
        b_times = _time_runs(before_fn, runs=runs)
        a_times = _time_runs(after_fn, runs=runs)
        b_med, b_iqr = _summarize(b_times)
        a_med, a_iqr = _summarize(a_times)
        speedup = b_med / a_med if a_med > 0 else float("inf")
        print(f"{label:<58} {b_med:7.2f}±{b_iqr:<4.2f} {a_med:7.2f}±{a_iqr:<4.2f} {speedup:8.2f}x")
        print(f"   limiter: {limiter}")
    print("=" * 98)


if __name__ == "__main__":
    main()
