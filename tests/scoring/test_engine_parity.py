"""Differential tests binding the CLI and API scoring engines.

``api/scoring.py`` states that it "must match the CLI scoring module exactly"
and duplicates its formulas, reference values, and qualification gates. Today
that invariant does hold, and it is not unenforced — but the enforcement is
*incidental*. It rides on hardcoded expectations maintained separately in each
side's own unit tests, plus a handful of integration paths that happen to cross
the boundary (``test_report_scoring_from_sections.py`` feeds CLI-derived scores
through ``recompute_and_verify``; ``test_run_upload_flow.py`` exercises both).
Update one engine and its own tests together and those can all stay green while
the two implementations disagree.

These tests make the invariant structural instead. They compare the two
implementations directly over a shared input sweep rather than re-asserting
expected values against each engine separately, so an edit to one side fails
here until the other follows.

Scope, stated plainly: this is preventative, not a bug report. No divergence
exists at the time of writing, and drift larger than ``DEFAULT_TOLERANCE``
(0.01) would already be caught by the incidental coverage above. What this adds
is the sub-tolerance band — drift small enough that ``recompute_and_verify``
still returns ``verified`` — which is invisible in production precisely because
it is quiet, and which compounds across edits.

Equality is asserted exactly, not within a tolerance. Both engines evaluate the
identical float expression in the identical order, so agreement is bitwise; a
tolerance here would hide exactly the small drift these tests exist to catch.
"""

from __future__ import annotations

import random
from math import isfinite

import pytest

from api import scoring as api_scoring
from ornn_bench import scoring as cli_scoring

# Values chosen so the composite and both floors land exactly on a grade
# boundary: with unit references, ornn = 55*x + 45*x = 100*x.
BOUNDARY_RATIOS: tuple[float, ...] = (0.6, 0.7, 0.8, 0.9, 1.0)

# One ulp-ish nudge either side of each boundary, where a threshold comparison
# that drifted between the engines would first show up.
BOUNDARY_EPSILON = 1e-9

INVALID_METRICS: tuple[float | None, ...] = (
    None,
    float("nan"),
    float("inf"),
    float("-inf"),
    -0.0001,
    -1.0,
)


def _metric_sweep() -> list[tuple[float | None, float | None]]:
    """Build the shared (a, b) input sweep.

    The formula is linear with no branching past the validity guards, so a full
    cartesian product buys nothing over a curated set: each invalid value is
    exercised on both sides of the signature, each magnitude regime once, and
    every grade boundary with one epsilon either side. A small seeded random
    sample catches drift that happens to leave the grid intact.
    """
    pairs: list[tuple[float | None, float | None]] = [
        (0.0, 0.0),
        (0.0, 1.0),
        (1.0, 0.0),
        (1e-12, 1.0),
        (0.5, 1.5),
        (1.0, 1.0),
        (1.5, 0.5),
        (1e6, 1.0),
    ]

    # Each invalid value on the left, then on the right: the guards are
    # evaluated per-argument and could drift on either.
    pairs.extend((invalid, 1.0) for invalid in INVALID_METRICS)
    pairs.extend((1.0, invalid) for invalid in INVALID_METRICS)

    for ratio in BOUNDARY_RATIOS:
        for offset in (-BOUNDARY_EPSILON, 0.0, BOUNDARY_EPSILON):
            pairs.append((ratio + offset, ratio + offset))

    rng = random.Random(20260731)
    pairs.extend((rng.uniform(0.0, 2.0), rng.uniform(0.0, 2.0)) for _ in range(8))
    return pairs


METRIC_SWEEP = _metric_sweep()

# The same sweep on the 0-100 scale `determine_qualification` actually sees.
# Feeding it raw ratios would land almost every case in Below and never exercise
# a gate, which is the opposite of what this file is for.
SCORE_SWEEP: list[tuple[float | None, float | None]] = [
    (
        a if a is None or not isfinite(a) or a < 0 else a * 100.0,
        b if b is None or not isfinite(b) or b < 0 else b * 100.0,
    )
    for a, b in METRIC_SWEEP
]

# Reference overrides, including the invalid ones both engines must reject.
# Keyed generically so the same sweep drives Ornn-I and Ornn-T. Production
# always scores with unit references, so these guard the parameter's contract
# rather than a path either engine takes in practice — but the full
# METRIC_SWEEP runs under each override because non-unit references are
# exactly where rearranged arithmetic can drift by an ulp; division by 1.0 is
# exact and hides it.
REF_SWEEP: tuple[tuple[float, float], ...] = (
    (2.0, 0.5),
    (2039.5, 1782.6),
    (891.3, 148.32),
    (0.0, 1.0),
    (float("nan"), 1.0),
    (float("inf"), 1.0),
    (-1.0, 1.0),
)


def _identical(left: float | None, right: float | None) -> bool:
    """Compare two optional scores.

    Neither engine can return NaN — NaN inputs and non-positive, NaN, or
    infinite references are all rejected to ``None`` before any arithmetic — so
    plain equality is the whole comparison.
    """
    if left is None or right is None:
        return left is right
    return left == right


class TestReferenceParity:
    """The engines must start from the same reference values."""

    def test_default_refs_are_identical(self) -> None:
        assert cli_scoring.DEFAULT_REFS == api_scoring.DEFAULT_REFS

    def test_qualification_values_are_identical(self) -> None:
        cli_values = {member.value for member in cli_scoring.Qualification}
        api_values = {member.value for member in api_scoring.Qualification}

        assert cli_values == api_values


class TestFormulaParity:
    """Both engines must produce the same score for the same inputs."""

    @pytest.mark.parametrize(("bw", "fp8"), METRIC_SWEEP)
    def test_ornn_i_agrees(self, bw: float | None, fp8: float | None) -> None:
        assert _identical(
            cli_scoring.compute_ornn_i(bw, fp8),
            api_scoring.compute_ornn_i(bw, fp8),
        )

    @pytest.mark.parametrize(("bf16", "ar"), METRIC_SWEEP)
    def test_ornn_t_agrees(self, bf16: float | None, ar: float | None) -> None:
        assert _identical(
            cli_scoring.compute_ornn_t(bf16, ar),
            api_scoring.compute_ornn_t(bf16, ar),
        )

    @pytest.mark.parametrize(("first_ref", "second_ref"), REF_SWEEP)
    def test_ornn_i_agrees_under_reference_overrides(
        self, first_ref: float, second_ref: float
    ) -> None:
        refs = {"bw_ref": first_ref, "fp8_ref": second_ref}

        for bw, fp8 in METRIC_SWEEP:
            assert _identical(
                cli_scoring.compute_ornn_i(bw, fp8, **refs),
                api_scoring.compute_ornn_i(bw, fp8, **refs),
            ), f"diverged at bw={bw!r} fp8={fp8!r} refs={refs!r}"

    @pytest.mark.parametrize(("first_ref", "second_ref"), REF_SWEEP)
    def test_ornn_t_agrees_under_reference_overrides(
        self, first_ref: float, second_ref: float
    ) -> None:
        refs = {"bf16_ref": first_ref, "ar_ref": second_ref}

        for bf16, ar in METRIC_SWEEP:
            assert _identical(
                cli_scoring.compute_ornn_t(bf16, ar, **refs),
                api_scoring.compute_ornn_t(bf16, ar, **refs),
            ), f"diverged at bf16={bf16!r} ar={ar!r} refs={refs!r}"

    def test_invalid_metrics_are_rejected_by_both(self) -> None:
        for invalid in INVALID_METRICS:
            assert cli_scoring.compute_ornn_i(invalid, 1.0) is None
            assert api_scoring.compute_ornn_i(invalid, 1.0) is None
            assert cli_scoring.compute_ornn_t(1.0, invalid) is None
            assert api_scoring.compute_ornn_t(1.0, invalid) is None


class TestQualificationParity:
    """Both engines must assign the same grade, especially at the gates."""

    @pytest.mark.parametrize(("ornn_i", "ornn_t"), SCORE_SWEEP)
    def test_qualification_agrees(self, ornn_i: float | None, ornn_t: float | None) -> None:
        cli_grade = cli_scoring.determine_qualification(ornn_i, ornn_t)
        api_grade = api_scoring.determine_qualification(ornn_i, ornn_t)

        assert (cli_grade.value if cli_grade is not None else None) == api_grade

    @pytest.mark.parametrize(
        ("ornn_i", "ornn_t"),
        [
            (90.0, 90.0),
            (100.0, 80.0),
            (80.0, 100.0),
            (100.0, 79.999999),
            (89.999999, 90.0),
            (70.0, 70.0),
            (80.0, 60.0),
            (60.0, 80.0),
            (59.999999, 80.0),
            (69.999999, 70.0),
        ],
    )
    def test_qualification_agrees_on_the_gates(self, ornn_i: float, ornn_t: float) -> None:
        cli_grade = cli_scoring.determine_qualification(ornn_i, ornn_t)
        api_grade = api_scoring.determine_qualification(ornn_i, ornn_t)

        assert cli_grade is not None
        assert cli_grade.value == api_grade

    def test_grade_thresholds_are_pinned(self) -> None:
        """A threshold change must be a deliberate edit to this test.

        The gates are a commercial commitment, not an implementation detail:
        moving one silently regrades every machine ever benchmarked.
        """
        assert cli_scoring.determine_qualification(90.0, 90.0) is (
            cli_scoring.Qualification.PREMIUM
        )
        assert cli_scoring.determine_qualification(89.999999, 90.0) is (
            cli_scoring.Qualification.STANDARD
        )
        assert cli_scoring.determine_qualification(100.0, 79.999999) is (
            cli_scoring.Qualification.STANDARD
        )
        assert cli_scoring.determine_qualification(70.0, 70.0) is (
            cli_scoring.Qualification.STANDARD
        )
        assert cli_scoring.determine_qualification(69.999999, 70.0) is (
            cli_scoring.Qualification.BELOW
        )
        assert cli_scoring.determine_qualification(100.0, 59.999999) is (
            cli_scoring.Qualification.BELOW
        )
