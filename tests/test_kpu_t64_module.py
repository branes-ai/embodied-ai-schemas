"""KPU-T64 module concept (branes-ai/embodied-ai-schemas#125).

Three module entries, one per T64 process-node SKU (16 nm default, 7 nm and
12 nm variants for the sweep). Each contains its SKU, mirrors its power and
performance, lists a memory package matching the SKU's memory, and states no
PCB, placement, size, mass or cost: graphs derives those.
"""

from __future__ import annotations

import pytest

from embodied_schemas import check_board_layout, load_board_components, load_compute_products

NODES = ("16nm_tsmc_ffp", "7nm_tsmc_hpc", "12nm_gf_fdx")


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def components():
    return load_board_components()


def _pair(products, node):
    return (
        products[f"branes_kpu_t64_module_{node}"],
        products[f"kpu_t64_32x32_lp5x4_{node}"],
    )


@pytest.mark.parametrize("node", NODES)
def test_module_contains_its_sku(products, node):
    module, chip = _pair(products, node)
    assert module.kind.value == "module"
    assert [(r.id, r.count) for r in module.contains] == [(chip.id, 1)]
    assert not module.dies


@pytest.mark.parametrize("node", NODES)
def test_power_and_performance_mirror_the_sku(products, node):
    module, chip = _pair(products, node)
    assert module.performance == chip.performance
    mp, cp = module.power, chip.power
    assert (mp.tdp_watts, mp.max_power_watts, mp.min_power_watts) == (
        cp.tdp_watts,
        cp.max_power_watts,
        cp.min_power_watts,
    )
    assert mp.idle_power_watts == cp.idle_power_watts
    assert mp.default_thermal_profile == cp.default_thermal_profile
    assert [
        (t.name, t.tdp_watts, t.clock_mhz, t.cooling_solution_id) for t in mp.thermal_profiles
    ] == [(t.name, t.tdp_watts, t.clock_mhz, t.cooling_solution_id) for t in cp.thermal_profiles]


@pytest.mark.parametrize("node", NODES)
def test_memory_package_matches_the_sku(products, components, node):
    module, chip = _pair(products, node)
    mem = chip.dies[0].blocks[0].memory
    parts = [
        (components[r.component_id], r.count)
        for r in module.board.components
        if components[r.component_id].memory is not None
    ]
    capacity_gb = sum(c.memory.capacity_gbit * n for c, n in parts) / 8
    width = sum(c.memory.bus_width_bits * n for c, n in parts)
    assert capacity_gb == pytest.approx(mem.memory_size_gb)
    assert width == mem.memory_bus_bits
    assert module.memory.memory_gb == mem.memory_size_gb
    assert module.memory.memory_bandwidth_gbps == mem.memory_bandwidth_gbps
    assert module.memory.memory_type.lower() == mem.memory_type.value
    for comp, _ in parts:  # a package of another type must say it is a stand-in
        if comp.memory.dram_type != mem.memory_type:
            ref = next(r for r in module.board.components if r.component_id == comp.id)
            assert ref.notes.startswith("Stand-in"), (module.id, comp.id)


@pytest.mark.parametrize("node", NODES)
def test_board_is_left_to_graphs(products, components, node):
    module, _ = _pair(products, node)
    assert module.board.pcb is None and not module.board.placements
    assert module.swapc2 is None  # size, mass and cost are derived in graphs (G2)
    errors, warnings = check_board_layout(products, components)
    assert not [e for e in errors if e.startswith(module.id)]
    assert not [w for w in warnings if w.startswith(module.id)]


def test_io_list_is_the_same_across_variants(products):
    modules = [products[f"branes_kpu_t64_module_{n}"] for n in NODES]
    assert all(m.interfaces == modules[0].interfaces for m in modules)

    def parts(m):
        return [(r.component_id, r.count, r.role) for r in m.board.components]

    assert all(parts(m) == parts(modules[0]) for m in modules)
    assert modules[0].interfaces.camera_csi > 0
