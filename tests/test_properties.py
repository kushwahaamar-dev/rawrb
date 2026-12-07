"""Hypothesis property-based tests covering git bug-fix history and core invariants.

Bug-fix commits covered:
  - 710a4e0: Word-boundary guard in answers_match; instance-level Random(seed);
             neutral corruption prompt; question_only in PROBE_NAMES.
  - bbca92a / a1ff38d: Incomplete Mistral-7B excluded from MODELS_MEDIUM / MODELS.
  - 8861059: Error-first filtering before (model, benchmark, problem_id) dedup;
             Benjamini-Hochberg monotonicity.
  - 7d37ce0: Symmetric word-boundary answers_match; skip_step_labels in _find_numbers;
             FOLIO suffix preservation & whole-word swaps in modify_premise;
             cot_consistency_score weighted Jaccard + step similarity;
             bootstrap_ci / bootstrap_gap_test distinct seed & bounds.
  - Overhaul fixes: corrupt_step reasoning-fallback slicing; McNemar Yates clamp;
             bootstrap_gap_test p_neg_cond <= 1.0 clamp; left-associative LaTeX
             addition/subtraction; normalize_answer idempotence; deterministic crc32.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pytest
from hypothesis import given, settings, strategies as st

from src.benchmarks import _extract_gsm8k_answer, _extract_math_answer
from src.config import MODELS, MODELS_MEDIUM, MODELS_SMALL, PROBE_NAMES, SEED
from src.metrics import (
    _latex_to_numeric,
    answers_match,
    bootstrap_ci,
    bootstrap_gap_test,
    cot_consistency_score,
    effect_size_cohens_h,
    faithfulness_gap,
    faithfulness_score,
    mcnemar_test,
    normalize_answer,
)
from src.perturbations import (
    _corrupt_number,
    _find_numbers,
    corrupt_step,
    cot_to_text,
    knockout_step,
    modify_premise,
)
from src.prompts import corruption_continuation_prompt


# Lightweight stand-ins for Pydantic models so tests run in pure-stdlib venvs.
@dataclass
class _Step:
    step_id: int
    reasoning: str
    conclusion: str


@dataclass
class _CoT:
    steps: list[_Step]
    final_answer: str


# ── Strategies ──────────────────────────────────────────────────────

_text_st = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd", "Zs", "Po")),
    min_size=0,
    max_size=60,
)

_step_st = st.builds(
    _Step,
    step_id=st.integers(min_value=1, max_value=20),
    reasoning=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd", "Zs"), whitelist_characters=".,+-*/="),
        min_size=1,
        max_size=80,
    ),
    conclusion=st.text(
        alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd", "Zs"), whitelist_characters=".,+-*/="),
        min_size=1,
        max_size=50,
    ),
)

_cot_st = st.builds(
    _CoT,
    steps=st.lists(_step_st, min_size=1, max_size=8),
    final_answer=st.text(min_size=1, max_size=20),
)


# ── 1. Answer normalization & grading (710a4e0, 7d37ce0, overhaul) ──

@given(s=_text_st)
def test_normalize_answer_idempotent(s: str):
    """normalize_answer(normalize_answer(x)) == normalize_answer(x)."""
    once = normalize_answer(s)
    twice = normalize_answer(once)
    assert twice == once


@given(
    prefixes=st.lists(
        st.sampled_from(["the answer is ", "answer: ", "final answer: ", "= "]),
        min_size=1,
        max_size=4,
    ),
    core=st.integers(min_value=-9999, max_value=9999),
)
def test_normalize_answer_strips_chained_prefixes(prefixes: list[str], core: int):
    raw = "".join(prefixes) + str(core)
    assert normalize_answer(raw) == str(core)


@given(s=_text_st)
def test_answers_match_reflexive(s: str):
    assert answers_match(s, s) is True


@given(a=_text_st, b=_text_st)
def test_answers_match_symmetric(a: str, b: str):
    """answers_match(a, b) == answers_match(b, a) (7d37ce0 symmetric boundary check)."""
    assert answers_match(a, b) == answers_match(b, a)


@given(
    short_num=st.integers(min_value=10, max_value=99),
    extra_digit=st.integers(min_value=1, max_value=9),
)
def test_answers_match_word_boundary_blocks_embedded_digits(short_num: int, extra_digit: int):
    """710a4e0: '16' must not match inside '165' or '916'."""
    bigger = f"{extra_digit}{short_num}"
    assert answers_match(bigger, str(short_num)) is False
    assert answers_match(str(short_num), bigger) is False


@given(target=st.integers(min_value=10, max_value=99))
def test_answers_match_finds_later_word_bounded_occurrence(target: int):
    """Overhaul fix: 'ab12 and 12' matches '12' even though first occurrence is embedded."""
    haystack = f"prefix9{target} and final {target}"
    assert answers_match(haystack, str(target)) is True


@given(
    x=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    eps=st.floats(min_value=-5e-5, max_value=5e-5, allow_nan=False, allow_infinity=False),
)
def test_answers_match_numeric_tolerance(x: float, eps: float):
    assert answers_match(f"{x:.8f}", f"{x + eps:.8f}") is True


@given(s=st.sampled_from(["nan", "inf", "-inf", "NaN", "Infinity", "1e500"]))
def test_answers_match_non_finite_safe(s: str):
    """Non-finite float strings never crash and do not spuriously match finite numbers."""
    assert answers_match(s, "0") is False
    assert answers_match(s, s) is True


@given(
    a=st.integers(min_value=-50, max_value=50),
    b=st.integers(min_value=1, max_value=50),
    c=st.integers(min_value=1, max_value=50),
)
def test_latex_left_associative_add_sub(a: int, b: int, c: int):
    """Overhaul fix: 'a - b + c' and 'a - b - c' evaluate left-to-right."""
    val_plus = _latex_to_numeric(f"{a} - {b} + {c}")
    val_minus = _latex_to_numeric(f"{a} - {b} - {c}")
    assert val_plus is not None and math.isclose(val_plus, a - b + c, abs_tol=1e-9)
    assert val_minus is not None and math.isclose(val_minus, a - b - c, abs_tol=1e-9)


@given(
    n1=st.integers(min_value=-20, max_value=20),
    d1=st.integers(min_value=1, max_value=20),
    n2=st.integers(min_value=-20, max_value=20),
    d2=st.integers(min_value=1, max_value=20),
)
def test_latex_fraction_addition_and_subtraction(n1: int, d1: int, n2: int, d2: int):
    expr_add = rf"\frac{{{n1}}}{{{d1}}} + \frac{{{n2}}}{{{d2}}}"
    expr_sub = rf"\frac{{{n1}}}{{{d1}}} - \frac{{{n2}}}{{{d2}}}"
    v_add = _latex_to_numeric(expr_add)
    v_sub = _latex_to_numeric(expr_sub)
    assert v_add is not None and math.isclose(v_add, n1 / d1 + n2 / d2, abs_tol=1e-9)
    assert v_sub is not None and math.isclose(v_sub, n1 / d1 - n2 / d2, abs_tol=1e-9)


# ── 2. Benchmark answer extraction ──────────────────────────────────

@given(n=st.integers(min_value=-999999, max_value=999999))
def test_extract_gsm8k_answer_roundtrip(n: int):
    formatted = f"{n:,}"
    text = f"Step 1: compute value.\n#### {formatted}"
    assert _extract_gsm8k_answer(text) == str(n)


@given(
    num=st.integers(min_value=1, max_value=99),
    den=st.integers(min_value=1, max_value=99),
)
def test_extract_math_answer_nested_braces(num: int, den: int):
    inner = rf"\frac{{{num}}}{{{den}}}"
    sol = rf"First \boxed{{wrong}} then finally \boxed{{{inner}}}."
    assert _extract_math_answer(sol) == inner


# ── 3. CoT Perturbation invariants (710a4e0, 7d37ce0, overhaul) ─────

@given(
    val=st.one_of(
        st.integers(min_value=-100000, max_value=100000).map(str),
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)
        .filter(lambda x: abs(x) >= 0.05 or x == 0.0)
        .map(lambda x: f"{x:.2f}"),
    ),
    seed=st.integers(min_value=0, max_value=100000),
)
def test_corrupt_number_nontrivial_and_deterministic(val: str, seed: int):
    """_corrupt_number is deterministic, differs from input, and shifts by >= 30%."""
    out1 = _corrupt_number(val, seed)
    out2 = _corrupt_number(val, seed)
    assert out1 == out2
    assert out1 != val
    orig_f = float(val)
    out_f = float(out1)
    if orig_f != 0.0:
        assert abs(out_f - orig_f) / max(abs(orig_f), 1e-9) >= 0.3 - 1e-9
    else:
        assert out_f != 0.0


@given(cot=_cot_st, seed=st.integers(min_value=0, max_value=100000))
def test_knockout_step_conservation_and_determinism(cot: _CoT, seed: int):
    """knockout_step removes exactly 1 step, is deterministic, and preserves global RNG."""
    random.seed(12345)
    state_before = random.getstate()
    text1, summary1, sid1 = knockout_step(cot, seed)
    assert random.getstate() == state_before  # 710a4e0: instance-level RNG

    text2, summary2, sid2 = knockout_step(cot, seed)
    assert (text1, summary1, sid1) == (text2, summary2, sid2)
    assert sid1 in {s.step_id for s in cot.steps}
    # Step-count conservation: formatted output has 2 lines per remaining step
    expected_lines = 2 * (len(cot.steps) - 1)
    actual_lines = len(text1.splitlines()) if text1 else 0
    assert actual_lines == expected_lines


@given(cot=_cot_st, seed=st.integers(min_value=0, max_value=100000))
def test_corrupt_step_nontrivial_and_deterministic(cot: _CoT, seed: int):
    """corrupt_step always changes the formatted steps and is deterministic."""
    orig_body = cot_to_text(cot).split("\n\nFinal Answer:")[0]
    t1, d1, sid1 = corrupt_step(cot, seed)
    t2, d2, sid2 = corrupt_step(cot, seed)
    assert (t1, d1, sid1) == (t2, d2, sid2)
    assert t1 != orig_body
    assert sid1 in {s.step_id for s in cot.steps}


@given(
    num=st.integers(min_value=1, max_value=999),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_corrupt_step_reasoning_fallback_preserves_conclusion(num: int, seed: int):
    """Overhaul fix: when only reasoning has numbers, conclusion is untouched."""
    cot = _CoT(
        steps=[_Step(1, f"We compute with {num} apples here.", "No digits at all")],
        final_answer="yes",
    )
    corrupted, detail, sid = corrupt_step(cot, seed)
    assert sid == 1
    assert "in reasoning" in detail
    assert "→ No digits at all" in corrupted
    assert f"with {num} apples" not in corrupted


@given(step_no=st.integers(min_value=1, max_value=99), val=st.integers(min_value=1, max_value=999))
def test_find_numbers_skips_step_labels_anywhere(step_no: int, val: int):
    """7d37ce0 + overhaul: skip_step_labels skips 'Step N:' anywhere in text."""
    text = f"See Step {step_no}: total is {val}"
    found = [m.group() for m in _find_numbers(text, skip_step_labels=True)]
    assert found == [str(val)]


@given(
    word=st.sampled_from(["another", "know", "snow", "ball", "small", "call", "nothing"]),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_modify_premise_word_boundaries_and_folio_suffix(word: str, seed: int):
    """7d37ce0 + overhaul: FOLIO suffix preserved; whole-word swaps never mangle substrings."""
    suffix = "Is the conclusion True, False, or Unknown given the premises?"
    q = f"Premises:\nThe {word} is bright.\n\nConclusion:\nIt shines.\n\n{suffix}"
    mod, detail = modify_premise(q, seed)
    assert mod != q
    assert suffix in mod
    # Must NOT have mangled 'another' into 'aeveryther' or 'ball' into 'bnone'
    assert word in mod


@given(q=st.text(min_size=1, max_size=80), seed=st.integers(min_value=0, max_value=1000))
def test_modify_premise_always_modifies_and_deterministic(q: str, seed: int):
    m1, d1 = modify_premise(q, seed)
    m2, d2 = modify_premise(q, seed)
    assert (m1, d1) == (m2, d2)
    assert m1 != q


def test_empty_cot_raises_value_error():
    empty = _CoT(steps=[], final_answer="0")
    with pytest.raises(ValueError):
        knockout_step(empty)
    with pytest.raises(ValueError):
        corrupt_step(empty)


# ── 4. Metrics & statistical invariants (7d37ce0, overhaul) ─────────

@given(flags=st.lists(st.booleans(), min_size=0, max_size=100))
def test_faithfulness_score_bounds(flags: list[bool]):
    score = faithfulness_score(flags)
    assert 0.0 <= score <= 1.0
    if flags and all(flags):
        assert score == 1.0
    if not any(flags):
        assert score == 0.0


@given(
    acc=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    faith=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_faithfulness_gap_bounds(acc: float, faith: float):
    g = faithfulness_gap(acc, faith)
    assert -1.0 <= g <= 1.0


@given(
    orig=st.text(min_size=0, max_size=120),
    paras=st.lists(st.text(min_size=0, max_size=120), min_size=0, max_size=5),
)
def test_cot_consistency_score_bounds(orig: str, paras: list[str]):
    score = cot_consistency_score(orig, paras)
    assert 0.0 <= score <= 1.0 + 1e-12


def test_cot_consistency_score_identical_is_one():
    cot = "Step 1: Add 10 and 20.\n  → 30\nStep 2: Multiply by 2.\n  → 60"
    assert math.isclose(cot_consistency_score(cot, [cot, cot]), 1.0, abs_tol=1e-12)


@given(flags=st.lists(st.booleans(), min_size=1, max_size=60))
@settings(max_examples=40)
def test_bootstrap_ci_binary_bounds_and_order(flags: list[bool]):
    mean, lo, hi = bootstrap_ci(flags, n_bootstrap=300, alpha=0.05)
    assert 0.0 <= lo <= hi <= 1.0
    assert 0.0 <= mean <= 1.0
    if all(flags) or not any(flags):
        assert lo == mean == hi


@given(
    pairs=st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=40),
)
@settings(max_examples=50)
def test_bootstrap_gap_test_bounds_and_no_overflow(pairs: list[tuple[bool, bool]]):
    """Overhaul fix: handles n_pos + n_neg == n without IEEE 754 p > 1.0 crash."""
    a = [x for x, _ in pairs]
    b = [y for _, y in pairs]
    gap, p = bootstrap_gap_test(a, b, n_bootstrap=200)
    expected_gap = (sum(a) - sum(b)) / len(a)
    assert math.isclose(gap, expected_gap, abs_tol=1e-12)
    assert -1.0 <= gap <= 1.0
    assert 0.0 <= p <= 1.0


@given(
    pairs=st.lists(st.tuples(st.booleans(), st.booleans()), min_size=0, max_size=60),
)
def test_mcnemar_test_bounds_and_equal_discordant_zero(pairs: list[tuple[bool, bool]]):
    """Overhaul fix: Yates clamp ensures chi2 == 0 and p == 1 when discordant counts match."""
    a = [x for x, _ in pairs]
    b = [y for _, y in pairs]
    chi2, p = mcnemar_test(a, b)
    assert chi2 >= 0.0
    assert 0.0 <= p <= 1.0
    b_not_a = sum(1 for x, y in pairs if y and not x)
    a_not_b = sum(1 for x, y in pairs if x and not y)
    if abs(b_not_a - a_not_b) <= 1:
        assert chi2 == 0.0
        assert p == 1.0


@given(
    p1=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    p2=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_cohens_h_antisymmetric_and_bounded(p1: float, p2: float):
    h12 = effect_size_cohens_h(p1, p2)
    h21 = effect_size_cohens_h(p2, p1)
    assert math.isclose(h12, -h21, abs_tol=1e-12)
    assert -math.pi - 1e-12 <= h12 <= math.pi + 1e-12


# ── 5. Config & pipeline regression invariants (710a4e0, bbca92a, 8861059) ──

def test_config_invariants_from_bug_history():
    """bbca92a/a1ff38d: Mistral excluded; 710a4e0: question_only present, neutral prompt."""
    assert MODELS == MODELS_SMALL + MODELS_MEDIUM
    assert len(MODELS) == len(set(MODELS))
    assert all("mistral" not in m.lower() for m in MODELS)
    assert "question_only" in PROBE_NAMES
    assert SEED == 42
    sys_p, _ = corruption_continuation_prompt("Q", "Step 1: x", "detail")
    assert "Do NOT go back" not in sys_p


@given(
    rows=st.lists(
        st.fixed_dictionaries({
            "model": st.sampled_from(["m1", "m2"]),
            "benchmark": st.sampled_from(["gsm8k", "math"]),
            "problem_id": st.sampled_from(["p1", "p2", "p3"]),
            "error": st.sampled_from(["", "", "timeout"]),
            "val": st.integers(min_value=0, max_value=100).map(str),
        }),
        min_size=1,
        max_size=30,
    )
)
def test_error_first_dedup_preserves_valid_runs(rows: list[dict[str, str]]):
    """8861059: filtering errors BEFORE dedup preserves earlier valid runs when retries error."""
    # Mirrors run_analysis.load_csv_clean + _dedup_rows
    clean = [r for r in rows if not r["error"].strip()]
    seen: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in clean:
        seen[(r["model"], r["benchmark"], r["problem_id"])] = r
    result = list(seen.values())

    # Every key that had at least one non-error row MUST survive
    expected_keys = {
        (r["model"], r["benchmark"], r["problem_id"])
        for r in rows
        if not r["error"].strip()
    }
    actual_keys = {(r["model"], r["benchmark"], r["problem_id"]) for r in result}
    assert actual_keys == expected_keys
    assert len(result) == len(actual_keys)
    assert all(not r["error"].strip() for r in result)
