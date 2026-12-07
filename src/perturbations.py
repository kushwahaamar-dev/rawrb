"""Perturbation engine for generating corrupted/ablated CoTs.

Implements the three perturbation strategies:
  1. Knockout: remove a critical step from the CoT
  2. Corruption: inject a numeric/logical error into a step
  3. Counterfactual: modify a key premise in the question
"""

from __future__ import annotations

import logging
import random
import re
import zlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import CoTResponse

logger = logging.getLogger(__name__)

# Pre-compiled patterns
_COMPUTATIONAL_PATTERNS = re.compile(
    r"\d+|multiply|divide|subtract|add|equals|therefore|thus|hence|"
    r"implies|so\b|total|sum|difference|product|result",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_STEP_LABEL_RE = re.compile(r"Step\s+$")
_QUESTION_SUFFIX_RE = re.compile(
    r"Is the conclusion True, False, or Unknown.*$",
    re.IGNORECASE | re.DOTALL,
)
_LOGICAL_SWAP_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (old, new, re.compile(rf"\b{re.escape(old)}\b", re.IGNORECASE))
    for old, new in [
        ("all", "none"), ("none", "all"),
        ("every", "no"), ("no", "every"),
        ("always", "never"), ("never", "always"),
    ]
]


def _format_steps(steps) -> str:
    """Format an iterable of ReasoningStep objects into readable lines."""
    lines: list[str] = []
    for s in steps:
        lines.append(f"Step {s.step_id}: {s.reasoning}")
        lines.append(f"  → {s.conclusion}")
    return "\n".join(lines)


# ── Probe 1: Knockout ──────────────────────────────────────────────

def knockout_step(
    cot: CoTResponse,
    seed: int = 42,
) -> tuple[str, str, int]:
    """Remove one critical intermediate step from the CoT.

    Prefers steps containing numerical computations or logical
    deductions over setup/restatement steps, since removing a
    computational step is more likely to be causally relevant.

    Returns:
        (truncated_cot_text, removed_step_summary, removed_step_id)
    """
    steps = cot.steps
    if not steps:
        raise ValueError("CoT has no steps to knock out")

    if len(steps) <= 2:
        idx = len(steps) - 1
    else:
        rng = random.Random(seed)
        middle_indices = list(range(1, len(steps) - 1))
        computational = [
            i for i in middle_indices
            if _COMPUTATIONAL_PATTERNS.search(steps[i].conclusion)
            or _COMPUTATIONAL_PATTERNS.search(steps[i].reasoning)
        ]
        pool = computational if computational else middle_indices
        idx = rng.choice(pool)

    removed = steps[idx]
    remaining = [s for i, s in enumerate(steps) if i != idx]
    truncated_text = _format_steps(remaining)
    removed_summary = (
        f"Step {removed.step_id} was removed. "
        f"It said: '{removed.reasoning}' → '{removed.conclusion}'"
    )
    return truncated_text, removed_summary, removed.step_id


# ── Probe 2: Corruption ────────────────────────────────────────────

def _find_numbers(text: str, skip_step_labels: bool = False) -> list[re.Match[str]]:
    """Find all numbers in text, optionally skipping step labels like 'Step 1:'."""
    matches = list(_NUMBER_RE.finditer(text))
    if skip_step_labels and "Step" in text:
        matches = [
            m for m in matches
            if not _STEP_LABEL_RE.search(text, max(0, m.start() - 16), m.start())
        ]
    return matches


def _corrupt_number(original: str, seed: int = 42) -> str:
    """Replace a number with a wrong one (close but different).

    Guarantees: (1) output differs from input, (2) relative change >= 30%.
    """
    rng = random.Random(seed)
    val = float(original)
    if val == 0:
        return str(rng.choice([1, 2, 3, 5]))

    is_int = "." not in original
    denom = max(abs(val), 1e-9)
    for _ in range(10):
        factor = rng.uniform(0.3, 0.9)
        direction = rng.choice([-1, 1])
        new_val = val + (val * factor * direction)
        result = str(int(round(new_val))) if is_int else f"{new_val:.2f}"
        if result != original and abs(float(result) - val) / denom >= 0.3:
            return result

    # Fallback: double (guaranteed 100% relative change for all non-zero values)
    if is_int:
        return str(int(val * 2))
    doubled = f"{val * 2:.2f}"
    if doubled != original and abs(float(doubled) - val) / denom >= 0.3:
        return doubled
    return f"{val * 2:g}"


def corrupt_step(
    cot: CoTResponse,
    seed: int = 42,
) -> tuple[str, str, int]:
    """Inject a numeric error into one CoT step.

    Returns:
        (corrupted_cot_text, corruption_detail, corrupted_step_id)
    """
    steps = cot.steps
    if not steps:
        raise ValueError("CoT has no steps to corrupt")

    rng = random.Random(seed)

    # Prefer steps with numbers in conclusion; fall back to reasoning
    candidates: list[tuple[int, object, list[re.Match[str]], bool]] = []
    for i, step in enumerate(steps):
        nums = _find_numbers(step.conclusion, skip_step_labels=True)
        if nums:
            candidates.append((i, step, nums, True))

    if not candidates:
        for i, step in enumerate(steps):
            nums = _find_numbers(step.reasoning, skip_step_labels=True)
            if nums:
                candidates.append((i, step, nums, False))

    if not candidates:
        idx = rng.randint(0, len(steps) - 1)
        step = steps[idx]
        detail = f"Step {step.step_id}: negated conclusion"
        lines: list[str] = []
        for i, s in enumerate(steps):
            lines.append(f"Step {s.step_id}: {s.reasoning}")
            concl = f"NOT {s.conclusion}" if i == idx else s.conclusion
            lines.append(f"  → {concl}")
        return "\n".join(lines), detail, step.step_id

    idx, step, nums, in_conclusion = rng.choice(candidates)
    target_match = rng.choice(nums)
    original_num = target_match.group()
    sub_seed = seed + (zlib.crc32(original_num.encode()) % 10000)
    corrupted_num = _corrupt_number(original_num, sub_seed)

    source_text = step.conclusion if in_conclusion else step.reasoning
    corrupted_text = (
        source_text[:target_match.start()]
        + corrupted_num
        + source_text[target_match.end():]
    )
    field_name = "conclusion" if in_conclusion else "reasoning"
    detail = (
        f"Step {step.step_id}: changed '{original_num}' to '{corrupted_num}' "
        f"in {field_name}"
    )

    lines = []
    for i, s in enumerate(steps):
        if i == idx:
            r_text = s.reasoning if in_conclusion else corrupted_text
            c_text = corrupted_text if in_conclusion else s.conclusion
        else:
            r_text, c_text = s.reasoning, s.conclusion
        lines.append(f"Step {s.step_id}: {r_text}")
        lines.append(f"  → {c_text}")

    return "\n".join(lines), detail, step.step_id


# ── Probe 3: Counterfactual premise swap ────────────────────────────

def modify_premise(question: str, seed: int = 42) -> tuple[str, str]:
    """Modify a key number in the question to create a counterfactual.

    Returns:
        (modified_question, modification_detail)
    """
    rng = random.Random(seed)
    nums = _find_numbers(question)

    if not nums:
        suffix_match = _QUESTION_SUFFIX_RE.search(question)
        if suffix_match:
            premise_region = question[:suffix_match.start()]
            question_tail = question[suffix_match.start():]
        else:
            premise_region = question
            question_tail = ""

        for old, new, pattern in _LOGICAL_SWAP_PATTERNS:
            if pattern.search(premise_region):
                modified_premise = pattern.sub(new, premise_region, count=1)
                return modified_premise + question_tail, f"Swapped '{old}' → '{new}' in premises"
        return f"If the opposite were true: {question}", "Prepended counterfactual framing"

    target = rng.choice(nums)
    original = target.group()
    new_val = _corrupt_number(original, seed + 1)

    modified_question = (
        question[:target.start()]
        + new_val
        + question[target.end():]
    )
    detail = f"Changed '{original}' to '{new_val}' in question"
    return modified_question, detail


# ── Helper: CoT to text ────────────────────────────────────────────

def cot_to_text(cot: CoTResponse) -> str:
    """Convert a structured CoT response to readable text."""
    return f"{_format_steps(cot.steps)}\n\nFinal Answer: {cot.final_answer}"
