"""No compute product states a memory bandwidth its memory type cannot carry.

The per-pin rate a die's memory block implies (bandwidth over bus width) must
not exceed its memory type's JEDEC maximum. Several KPU SKUs once stated
LPDDR5 at 8000 MT/s (0.48.0 brought them down to 6400). The table lists
only the types whose maximum is settled; LPDDR5X is checked against the
rating of the packages a module lists instead (test_kpu_t64_module.py).
"""

from __future__ import annotations

import pytest

from embodied_schemas import load_compute_products

#: JEDEC maximum data rate, MT/s: JESD209-4 (LPDDR4 / LPDDR4X, 4266.67,
#: written 4266 or 4267) and JESD209-5 (LPDDR5).
JEDEC_MAX_MTPS = {"lpddr4": 4267, "lpddr4x": 4267, "lpddr5": 6400}

#: A stated bandwidth is rounded (68.3 GB/s for LPDDR4X-4267 on 128 bits
#: works back to 4269 MT/s), so a rate within 0.1 % of the maximum passes.
TOLERANCE = 1e-3


def _memory_blocks():
    for pid, cp in sorted(load_compute_products().items()):
        for die in cp.dies or []:
            for block in die.blocks:
                mem = getattr(block, "memory", None)
                bus = getattr(mem, "memory_bus_bits", None)
                if bus and getattr(mem, "memory_bandwidth_gbps", None):
                    yield pid, mem


def test_the_scan_finds_memory_blocks():
    assert sum(1 for _ in _memory_blocks()) > 20


def test_no_product_states_a_rate_above_its_memory_types_maximum():
    over = []
    for pid, mem in _memory_blocks():
        kind = mem.memory_type.value
        rate = mem.memory_bandwidth_gbps * 8000 / mem.memory_bus_bits
        if kind in JEDEC_MAX_MTPS and rate > JEDEC_MAX_MTPS[kind] * (1 + TOLERANCE):
            over.append(f"{pid}: {kind} at {rate:.0f} MT/s")
    assert not over, over
