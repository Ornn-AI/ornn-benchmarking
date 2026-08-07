"""Tests that unparsed benchmark output is scored as missing, not as zero.

A benchmark tool can exit successfully and still emit output the parser
recognises nothing in. The summary statistics then sit at their ``0.0``
defaults, which is indistinguishable from a genuine measurement of zero.

Without that distinction a reference-grade GPU is graded ``Below`` with
``score_status=valid`` and no diagnostic, because ``45 * 0.0`` is arithmetically
unremarkable. Each parser now sets an explicit error when the figure scoring
consumes is absent, which scoring already treats as a missing metric.

The fixtures below are reconstructed from the output code of the tools this
project shells out to, not captured from a run:

* nccl-tests prints ``N/A`` in the ``#wrong`` columns whenever correctness
  checking is off (``-c 0``), which no data row matches.
* ``nvbandwidth -j`` nests its results under ``nvbandwidth.testcases[]`` rather
  than at the top level, so every field the parser reads falls back to its
  default on genuine output.
"""

from __future__ import annotations

from ornn_bench.models import BenchmarkStatus, ScoreStatus, SectionResult
from ornn_bench.runbook.interconnect import collect_interconnect_matrix
from ornn_bench.runbook.parsers import parse_nccl_output, parse_nvbandwidth_json
from ornn_bench.scoring import SECTION_METRIC_REFS, derive_scores_from_sections

# Real nccl-tests output with correctness checking disabled (`-c 0`). NVIDIA's
# util.cu prints the #wrong columns as the literal "N/A" whenever error
# reporting is off:
#
#     PRINT("  %7s  %6s  %6s    N/A", timeStr, algBwStr, busBwStr);
#
# The data-row regex requires digits in those columns, so no row matches and the
# run parses as zero measurements while exiting 0.
NCCL_OUTPUT_CHECK_DISABLED = """\
# nThread 1 nGpus 8 minBytes 1073741824 maxBytes 1073741824 step: 1(bytes) iters: 100 validation: 0
#
#                                      out-of-place                       in-place
#       size         count      type   redop     root     time   algbw   busbw  #wrong     time   algbw   busbw  #wrong
#        (B)    (elements)                                (us)  (GB/s)  (GB/s)             (us)  (GB/s)  (GB/s)
  1073741824     268435456     float     sum       -1   4521.3  237.51  148.32     N/A   4498.7  238.70  148.32     N/A
# Avg bus bandwidth    : 148.32
"""

# The same run with checking enabled, which is what the default arguments in
# NCCL_TEST_CONFIG produce.
NCCL_OUTPUT_CHECK_ENABLED = """\
# nThread 1 nGpus 8 minBytes 1073741824 maxBytes 1073741824 step: 1(bytes) iters: 100 validation: 1
#
#       size         count      type   redop     root     time   algbw   busbw  #wrong     time   algbw   busbw  #wrong
  1073741824     268435456     float     sum       -1   4521.3  237.51  148.32       0   4498.7  238.70  148.32       0
# Avg bus bandwidth    : 148.32
"""

# Real `nvbandwidth -j` output. NVIDIA's json_output.cpp nests results under
# root["nvbandwidth"]["testcases"][i], writes matrix cells as strings, uses the
# literal "N/A" for pairs it could not measure, and emits min/max/average only
# under --verbose. The parser reads top-level keys, so every field falls back to
# its default and `max` — the value scoring consumes — is 0.0.
REAL_NVBANDWIDTH_OUTPUT = """\
{
  "nvbandwidth": {
    "Hostname": "node0",
    "CUDA Runtime Version": 12040,
    "testcases": [
      {
        "name": "device_to_device_memcpy_read_ce",
        "status": "Passed",
        "bandwidth_matrix": [["2039.5", "N/A"], ["N/A", "2039.5"]],
        "sum": 4079.0,
        "bandwidth_description": "memcpy CE GPU(row) -> GPU(column) bandwidth (GB/s)"
      }
    ]
  }
}
"""


def _sections(
    *,
    interconnect_metrics: dict[str, object],
    memory_metrics: dict[str, object],
) -> list[SectionResult]:
    """Build a reference-H100 section set with substitutable I/O metrics."""
    return [
        SectionResult(
            name="pre-flight",
            status=BenchmarkStatus.COMPLETED,
            metrics={"gpu_inventory": {"gpus": [{"uuid": "GPU-reference"}]}},
        ),
        SectionResult(
            name="compute",
            status=BenchmarkStatus.COMPLETED,
            metrics={
                "gpu_count": 1,
                "per_gpu": {
                    "gpu_0": {
                        "bf16": {"best": {"tflops": SECTION_METRIC_REFS["bf16"]}},
                        "fp8_e4m3": {"best": {"tflops": SECTION_METRIC_REFS["fp8"]}},
                    }
                },
            },
        ),
        SectionResult(
            name="memory",
            status=BenchmarkStatus.COMPLETED,
            metrics=memory_metrics,
        ),
        SectionResult(
            name="interconnect",
            status=BenchmarkStatus.COMPLETED,
            metrics=interconnect_metrics,
        ),
    ]


def _healthy_memory_metrics() -> dict[str, object]:
    """Memory metrics for a GPU measuring exactly the bandwidth reference."""
    return {"nvbandwidth_results": {"device_local_copy": {"max": SECTION_METRIC_REFS["bw"]}}}


def _healthy_interconnect_metrics() -> dict[str, object]:
    """Interconnect metrics for a GPU measuring exactly the all-reduce reference."""
    return {
        "bus_bandwidth_summary": {"all_reduce_1gb": {"avg_busbw": SECTION_METRIC_REFS["ar"]}},
        "nccl_results": {"all_reduce_1gb": {}},
    }


class TestParsersRejectAbsentMeasurements:
    """A summary the parser could not extract must not read as a measurement."""

    def test_nccl_output_with_an_average_is_accepted(self) -> None:
        result = parse_nccl_output(NCCL_OUTPUT_CHECK_ENABLED)

        assert result["avg_bus_bandwidth"] == 148.32
        assert "error" not in result

    def test_nccl_measured_zero_is_not_an_error(self) -> None:
        """An average of zero is a measurement, not an absence.

        The gate is whether the line parsed, not whether the value is truthy.
        """
        result = parse_nccl_output(
            NCCL_OUTPUT_CHECK_ENABLED.replace(
                "# Avg bus bandwidth    : 148.32", "# Avg bus bandwidth    : 0.00"
            )
        )

        assert result["avg_bus_bandwidth"] == 0.0
        assert "error" not in result

    def test_nccl_check_disabled_keeps_the_reported_average(self) -> None:
        """`-c 0` costs the per-size rows but not the figure scoring reads.

        The ``#wrong`` columns become ``N/A``, which no data row matches, so the
        run parses no rows. The ``# Avg bus bandwidth`` line still parses, and
        that is the value scoring consumes — so this must not be rejected.
        """
        result = parse_nccl_output(NCCL_OUTPUT_CHECK_DISABLED)

        assert result["results"] == []
        assert result["avg_bus_bandwidth"] == 148.32
        assert "error" not in result

    def test_nccl_output_without_an_average_is_an_error(self) -> None:
        result = parse_nccl_output(
            "# NCCL version 2.18.3+cuda12.1\nWARN Bootstrap : no socket interface\n"
        )

        assert result["avg_bus_bandwidth"] == 0.0
        assert "no average bus bandwidth" in result["error"]

    def test_nccl_rows_without_an_average_are_still_an_error(self) -> None:
        """Rows are not a substitute for the figure scoring reads.

        Gating on rows rather than on the average would accept this and score
        the ``0.0`` default — the defect this change exists to remove.
        """
        result = parse_nccl_output(
            NCCL_OUTPUT_CHECK_ENABLED.replace("# Avg bus bandwidth    : 148.32", "")
        )

        assert result["results"] != []
        assert result["avg_bus_bandwidth"] == 0.0
        assert "no average bus bandwidth" in result["error"]

    def test_nvbandwidth_empty_payload_is_an_error(self) -> None:
        result = parse_nvbandwidth_json("{}")

        assert result["max"] == 0.0
        assert "no peak bandwidth" in result["error"]

    def test_nvbandwidth_with_a_peak_is_accepted(self) -> None:
        result = parse_nvbandwidth_json(
            '{"testname": "t", "bandwidth_matrix": [[2039.5, 42.3], [42.3, 2039.5]],'
            ' "sum": 4163.6, "min": 42.3, "max": 2039.5}'
        )

        assert result["max"] == 2039.5
        assert "error" not in result

    def test_nvbandwidth_measured_zero_is_not_an_error(self) -> None:
        """A reported peak of zero is a measurement, not an absence.

        The gate is presence of the key, not truthiness. Regressing it to
        ``if not result["max"]`` would pass every other test in this file.
        """
        result = parse_nvbandwidth_json(
            '{"testname": "t", "bandwidth_matrix": [[0.0]], "sum": 0.0, "min": 0.0, "max": 0.0}'
        )

        assert result["max"] == 0.0
        assert "error" not in result

    def test_nvbandwidth_matrix_without_a_peak_is_an_error(self) -> None:
        """A parsed matrix is not a substitute for the figure scoring reads.

        nvbandwidth emits min/max only under ``--verbose``, which the memory
        runbook does not pass, so this is the shape a corrected nesting fix
        would produce. Gating on the matrix would accept it and score ``0.0``.
        """
        result = parse_nvbandwidth_json(
            '{"bandwidth_matrix": [["2039.5", "N/A"], ["N/A", "2039.5"]], "sum": 4079.0}'
        )

        assert result["bandwidth_matrix"] != []
        assert result["max"] == 0.0
        assert "no peak bandwidth" in result["error"]

    def test_real_nvbandwidth_output_is_an_error(self) -> None:
        """Genuine `nvbandwidth -j` output nests its results one level down.

        The parser reads top-level keys, so on real output `max` is 0.0 — the
        exact value scoring consumes. That was scored as a measured zero, which
        would cost 55 points on every run against real hardware once the compute
        parser is fixed; today the run errors on compute first, so the wrong
        grade is latent rather than active.
        """
        result = parse_nvbandwidth_json(REAL_NVBANDWIDTH_OUTPUT)

        assert result["max"] == 0.0
        assert "no peak bandwidth" in result["error"]


class TestScoringRejectsUnobservedMetrics:
    """Scoring must not read an absent measurement as a measured zero."""

    def test_reference_gpu_scores_100_when_every_metric_is_observed(self) -> None:
        result = derive_scores_from_sections(
            _sections(
                interconnect_metrics=_healthy_interconnect_metrics(),
                memory_metrics=_healthy_memory_metrics(),
            )
        )

        assert result.score_status == ScoreStatus.VALID
        assert result.ornn_i == 100.0
        assert result.ornn_t == 100.0

    def test_unobserved_all_reduce_does_not_silently_cost_45_points(self) -> None:
        """The regression: an unparseable NCCL run scored as ar=0.

        Ornn-T came back 55.0 with ``score_status=valid`` and no detail, and the
        reference GPU was graded ``Below``.
        """
        matrix = collect_interconnect_matrix(
            gpu_count=8,
            test_outputs={"all_reduce_1gb": "# NCCL version 2.18.3\nWARN Bootstrap : failed\n"},
        )

        result = derive_scores_from_sections(
            _sections(
                interconnect_metrics=matrix,
                memory_metrics=_healthy_memory_metrics(),
            )
        )

        assert result.ornn_t != 55.0
        assert result.ornn_t is None
        assert result.score_status == ScoreStatus.PARTIAL
        assert result.score_status_detail is not None
        assert "no average bus bandwidth" in result.score_status_detail
        assert result.ornn_i == 100.0

    def test_unobserved_bandwidth_does_not_silently_cost_55_points(self) -> None:
        result = derive_scores_from_sections(
            _sections(
                interconnect_metrics=_healthy_interconnect_metrics(),
                memory_metrics={
                    "nvbandwidth_results": {"device_local_copy": parse_nvbandwidth_json("{}")}
                },
            )
        )

        assert result.ornn_i is None
        assert result.score_status == ScoreStatus.PARTIAL
        assert result.score_status_detail is not None
        assert "no peak bandwidth" in result.score_status_detail
        assert result.ornn_t == 100.0

    def test_measured_zero_is_still_scored(self) -> None:
        """A genuine zero, parsed from real data rows, is a real measurement."""
        interconnect = _healthy_interconnect_metrics()
        interconnect["bus_bandwidth_summary"] = {"all_reduce_1gb": {"avg_busbw": 0.0}}

        result = derive_scores_from_sections(
            _sections(
                interconnect_metrics=interconnect,
                memory_metrics=_healthy_memory_metrics(),
            )
        )

        assert result.ornn_t == 55.0
        assert result.score_status == ScoreStatus.VALID
