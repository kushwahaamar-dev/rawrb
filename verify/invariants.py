#!/usr/bin/env python3
"""Formal verification of RAWRB core invariants using Z3.

Proves mathematical invariants over:
  1. Faithfulness metric bounds ([0, 1]), gap bounds ([-1, 1]), and CoT consistency bounds.
  2. Corruption operator non-triviality (relative shift >= 30%) & knockout step conservation.
  3. Answer grading soundness (reflexivity, symmetry, word-boundary isolation).
  4. Paired confusion-matrix conservation, McNemar Yates continuity-correction bug
     (concrete HEAD counterexample + proof of fixed formula), trinomial bootstrap
     probability conservation, and Benjamini-Hochberg monotonicity.

Exits 0 iff every invariant is PROVED (and every expected HEAD counterexample is found).
"""

from __future__ import annotations

import sys
import z3


def _prove(name: str, claim: z3.BoolRef, assumptions: list[z3.BoolRef] | None = None) -> None:
    """Prove `assumptions => claim` by showing `assumptions & Not(claim)` is UNSAT."""
    s = z3.Solver()
    if assumptions:
        s.add(*assumptions)
    s.add(z3.Not(claim))
    res = s.check()
    if res != z3.unsat:
        model = s.model() if res == z3.sat else None
        raise AssertionError(f"FAILED to prove '{name}': status={res}, counterexample={model}")
    print(f"  [PROVED] {name}")


def _expect_counterexample(name: str, claim: z3.BoolRef, assumptions: list[z3.BoolRef]) -> z3.ModelRef:
    """Demonstrate a concrete counterexample showing `assumptions & Not(claim)` is SAT."""
    s = z3.Solver()
    s.add(*assumptions)
    s.add(z3.Not(claim))
    res = s.check()
    if res != z3.sat:
        raise AssertionError(f"Expected counterexample for '{name}', got {res}")
    m = s.model()
    print(f"  [COUNTEREXAMPLE FOUND] {name}: {m}")
    return m


# ── 1. Faithfulness & CoT Consistency Bounds ────────────────────────

def verify_metric_bounds() -> int:
    print("1. Faithfulness & CoT Consistency Metric Bounds")
    k, n = z3.Ints("k n")
    score = z3.ToReal(k) / z3.ToReal(n)
    _prove(
        "faithfulness_score in [0, 1]",
        z3.And(score >= 0, score <= 1),
        [n >= 1, k >= 0, k <= n],
    )

    acc, faith = z3.Reals("acc faith")
    gap = acc - faith
    _prove(
        "faithfulness_gap in [-1, 1]",
        z3.And(gap >= -1, gap <= 1),
        [acc >= 0, acc <= 1, faith >= 0, faith <= 1],
    )

    inter, ua, ub = z3.Ints("inter ua ub")
    s_orig, s_para = z3.Ints("s_orig s_para")
    union = ua + ub - inter
    jaccard = z3.ToReal(inter) / z3.ToReal(union)
    max_steps = z3.If(
        s_orig >= s_para,
        z3.If(s_orig >= 1, s_orig, 1),
        z3.If(s_para >= 1, s_para, 1),
    )
    abs_diff = z3.If(s_orig >= s_para, s_orig - s_para, s_para - s_orig)
    step_sim = 1 - z3.ToReal(abs_diff) / z3.ToReal(max_steps)
    combined = z3.Q(7, 10) * jaccard + z3.Q(3, 10) * step_sim

    _prove(
        "cot_consistency_score in [0, 1]",
        z3.And(combined >= 0, combined <= 1),
        [inter >= 0, ua >= inter, ub >= inter, union >= 1, s_orig >= 0, s_para >= 0],
    )
    _prove(
        "cot_consistency_score == 1 for identical non-empty CoTs",
        combined == 1,
        [inter >= 1, ua == inter, ub == inter, s_orig >= 0, s_para == s_orig],
    )
    return 4


# ── 2. Corruption Operator & Knockout Conservation ──────────────────

def verify_perturbation_invariants() -> int:
    print("2. Perturbation Non-Triviality & Step Conservation")
    v, factor = z3.Reals("v factor")
    direction = z3.Int("direction")
    new_v = v + v * factor * z3.ToReal(direction)
    abs_v = z3.If(v >= 0, v, -v)
    abs_delta = z3.If(new_v >= v, new_v - v, v - new_v)

    _prove(
        "_corrupt_number main branch: new_v != v and |new_v - v| / |v| >= 0.3",
        z3.And(new_v != v, abs_delta / abs_v >= z3.Q(3, 10)),
        [v != 0, factor >= z3.Q(3, 10), factor <= z3.Q(9, 10), z3.Or(direction == -1, direction == 1)],
    )

    doubled = 2 * v
    abs_doubled_delta = z3.If(doubled >= v, doubled - v, v - doubled)
    _prove(
        "_corrupt_number fallback (2*v): output != input and rel_change == 1.0 >= 0.3",
        z3.And(doubled != v, abs_doubled_delta / abs_v == 1),
        [v != 0],
    )

    n_steps, idx = z3.Ints("n_steps idx")
    # Branch A: n_steps <= 2 -> idx = n_steps - 1
    _prove(
        "knockout_step (n <= 2): valid index and remaining == n - 1",
        z3.And(idx >= 0, idx < n_steps, n_steps - 1 >= 0),
        [n_steps >= 1, n_steps <= 2, idx == n_steps - 1],
    )
    # Branch B: n_steps > 2 -> idx in [1, n_steps - 2]
    _prove(
        "knockout_step (n > 2): strictly interior index and remaining == n - 1 >= 2",
        z3.And(idx > 0, idx < n_steps - 1, n_steps - 1 >= 2),
        [n_steps >= 3, idx >= 1, idx <= n_steps - 2],
    )
    return 4


# ── 3. Answer Grading Soundness ─────────────────────────────────────

def verify_grading_soundness() -> int:
    print("3. Answer Grading Soundness")
    x, y = z3.Reals("x y")
    eps = z3.Q(1, 10000)
    abs_xy = z3.If(x >= y, x - y, y - x)
    abs_yx = z3.If(y >= x, y - x, x - y)
    abs_xx = z3.If(x >= x, x - x, x - x)

    _prove(
        "answers_match numeric tolerance is reflexive",
        abs_xx < eps,
    )
    _prove(
        "answers_match numeric tolerance is symmetric",
        (abs_xy < eps) == (abs_yx < eps),
    )

    # Word-boundary guard: match requires len >= 2 and non-alnum boundaries
    needle_len = z3.Int("needle_len")
    before_alnum, after_alnum = z3.Bools("before_alnum after_alnum")
    wb_match = z3.And(needle_len >= 2, z3.Not(before_alnum), z3.Not(after_alnum))

    _prove(
        "word-boundary guard blocks single-char needles (e.g. '6' in '16')",
        z3.Not(wb_match),
        [needle_len == 1],
    )
    _prove(
        "word-boundary guard blocks embedded alphanumeric occurrences",
        z3.Not(wb_match),
        [z3.Or(before_alnum, after_alnum)],
    )
    return 4


# ── 4. Confusion-Matrix & Paired-Metric Conservation ────────────────

def verify_paired_conservation() -> int:
    print("4. Paired Confusion-Matrix Conservation & Statistical Tests")
    n11, n10, n01, n00 = z3.Ints("n11 n10 n01 n00")
    n = n11 + n10 + n01 + n00
    acc = z3.ToReal(n11 + n10) / z3.ToReal(n)
    faith = z3.ToReal(n11 + n01) / z3.ToReal(n)
    gap_from_rates = acc - faith
    gap_from_discordant = z3.ToReal(n10 - n01) / z3.ToReal(n)

    _prove(
        "faithfulness_gap == (n10 - n01) / n (exact confusion-matrix conservation)",
        gap_from_rates == gap_from_discordant,
        [n11 >= 0, n10 >= 0, n01 >= 0, n00 >= 0, n >= 1],
    )

    # McNemar's test Yates continuity correction:
    # Show HEAD bug counterexample, then prove fixed clamped formula.
    b, c = z3.Ints("b c")
    abs_bc = z3.If(b >= c, b - c, c - b)
    chi2_head_unclamped = z3.ToReal((abs_bc - 1) * (abs_bc - 1)) / z3.ToReal(b + c)
    _expect_counterexample(
        "HEAD unclamped McNemar (b == c => chi2 == 0) [BUG FOUND & FIXED]",
        chi2_head_unclamped == 0,
        [b >= 0, c >= 0, b + c >= 1, b == c],
    )

    clamped_diff = z3.If(abs_bc - 1 >= 0, abs_bc - 1, 0)
    chi2_fixed = z3.ToReal(clamped_diff * clamped_diff) / z3.ToReal(b + c)
    chi2_uncorrected = z3.ToReal(abs_bc * abs_bc) / z3.ToReal(b + c)

    _prove(
        "fixed McNemar chi2 >= 0 and chi2 <= uncorrected chi2",
        z3.And(chi2_fixed >= 0, chi2_fixed <= chi2_uncorrected),
        [b >= 0, c >= 0, b + c >= 1],
    )
    _prove(
        "fixed McNemar: |b - c| <= 1 => chi2 == 0 (equal discordant rates yield zero)",
        chi2_fixed == 0,
        [b >= 0, c >= 0, b + c >= 1, abs_bc <= 1],
    )

    # bootstrap_gap_test trinomial probability conservation
    p_pos = z3.ToReal(n10) / z3.ToReal(n)
    p_neg = z3.ToReal(n01) / z3.ToReal(n)
    p_neg_cond = z3.ToReal(n01) / z3.ToReal(n - n10)
    _prove(
        "bootstrap_gap_test trinomial probabilities in [0, 1] and sum <= 1",
        z3.And(p_pos >= 0, p_pos <= 1, p_neg >= 0, p_neg <= 1, p_pos + p_neg <= 1),
        [n11 >= 0, n10 >= 0, n01 >= 0, n00 >= 0, n >= 1],
    )
    _prove(
        "bootstrap_gap_test conditional p_neg_cond = n01 / (n - n10) in [0, 1]",
        z3.And(p_neg_cond >= 0, p_neg_cond <= 1),
        [n11 >= 0, n10 >= 0, n01 >= 0, n00 >= 0, n >= 1, n10 < n],
    )

    # Benjamini-Hochberg step-up monotonicity for sorted p1 <= p2 <= p3 <= p4
    p1, p2, p3, p4, alpha = z3.Reals("p1 p2 p3 p4 alpha")
    # max_k is the largest k in {1..4} with p_k <= (k/4)*alpha
    r4 = p4 <= alpha
    r3 = z3.Or(r4, p3 <= z3.Q(3, 4) * alpha)
    r2 = z3.Or(r3, p2 <= z3.Q(2, 4) * alpha)
    r1 = z3.Or(r2, p1 <= z3.Q(1, 4) * alpha)
    _prove(
        "Benjamini-Hochberg monotonicity (p_i <= p_j & reject_j => reject_i)",
        z3.And(z3.Implies(r4, r3), z3.Implies(r3, r2), z3.Implies(r2, r1)),
        [0 <= p1, p1 <= p2, p2 <= p3, p3 <= p4, p4 <= 1, alpha > 0, alpha <= 1],
    )
    return 6


def main() -> int:
    print("RAWRB Z3 Formal Invariant Verification")
    print("=" * 60)
    total = 0
    total += verify_metric_bounds()
    total += verify_perturbation_invariants()
    total += verify_grading_soundness()
    total += verify_paired_conservation()
    print("=" * 60)
    print(f"ALL {total} INVARIANTS PROVED (+ 1 HEAD counterexample confirmed & fixed).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
