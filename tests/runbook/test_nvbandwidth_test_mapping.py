"""Tests that each memory benchmark invokes the nvbandwidth test it names.

nvbandwidth measures local-memory copies and peer-to-peer copies with different
tests, and names them accordingly (NVIDIA/nvbandwidth v0.8, testcase.h):

    device_local_copy           "between device buffers local to the GPU"
    device_to_device_memcpy_*   "between each pair of accessible peers"

Those are different hardware paths — local HBM versus the peer interconnect —
and do not measure the same quantity. `device_local_copy` is the source of the
`bw` component, which is 55% of Ornn-I, so naming one and running the other
silently scores the wrong thing.

`device_local_copy_sm` is a known misnomer rather than a bug to fix here: v0.8
registers no SM local-copy testcase (it arrives in v0.10), so the entry keeps a
peer test until the pinned tag moves. These tests pin that intent so the
distinction is not quietly re-broken in either direction.
"""

from __future__ import annotations

from ornn_bench.runbook.memory import NVBW_TEST_MAP, REQUIRED_TESTS
from ornn_bench.scoring import BW_COMPONENT_SOURCE

LOCAL_COPY_PREFIX = "device_local_copy"
PEER_TO_PEER_PREFIX = "device_to_device"


class TestTestNamesAreCorrect:
    """Each short name must resolve to the nvbandwidth test it claims."""

    def test_every_required_test_is_mapped(self) -> None:
        assert set(REQUIRED_TESTS) == set(NVBW_TEST_MAP)

    def test_local_copy_measures_local_memory(self) -> None:
        """The regression: this named local copy and ran peer-to-peer.

        `device_local_copy` mapped to `device_to_device_memcpy_read_ce`, so the
        memory-bandwidth component measured interconnect bandwidth instead.
        """
        nvbw_test = NVBW_TEST_MAP["device_local_copy"]

        assert nvbw_test.startswith(LOCAL_COPY_PREFIX), (
            f"device_local_copy runs {nvbw_test}, which is not a local-copy test"
        )
        assert not nvbw_test.startswith(PEER_TO_PEER_PREFIX)

    def test_sm_variant_stays_on_a_test_the_pinned_tag_provides(self) -> None:
        """`device_local_copy_sm` is a misnomer the pinned toolchain forces.

        nvbandwidth v0.8 registers one local-copy testcase and no SM variant;
        `device_local_copy_sm` first exists in v0.10. Mapping the short name to
        its literal spelling would make the pinned binary record an ERROR
        testcase while still exiting 0, which `run_nvbandwidth_test` — checking
        only the exit code — cannot distinguish from a real measurement. It
        stays on a test v0.8 has until the pin moves.
        """
        assert NVBW_TEST_MAP["device_local_copy_sm"] == "device_to_device_memcpy_read_sm"

    def test_no_two_short_names_run_the_same_test(self) -> None:
        """A collision means one of the two is mislabelled.

        This is what the original defect looked like: `device_local_copy` and
        `d2d_read` both resolved to `device_to_device_memcpy_read_ce`, so the
        suite ran one test twice and reported it under two names.
        """
        nvbw_tests = list(NVBW_TEST_MAP.values())

        assert len(nvbw_tests) == len(set(nvbw_tests))


class TestScoringReadsTheLocalCopyTest:
    """The bandwidth component must come from the local-memory measurement."""

    def test_bw_component_source_is_the_local_copy_test(self) -> None:
        assert BW_COMPONENT_SOURCE == "memory.nvbandwidth_results.device_local_copy.max"
        assert NVBW_TEST_MAP["device_local_copy"].startswith(LOCAL_COPY_PREFIX)
