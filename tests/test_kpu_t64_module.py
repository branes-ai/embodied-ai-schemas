"""KPU-T64 module concept (branes-ai/embodied-ai-schemas#125).

Three module entries per memory width, one per T64 process-node SKU (16 nm
default, 7 nm and 12 nm variants for the sweep), at 64 bits (lp5x4, one
memory package), 128 bits (lp5x8, two) and 256 bits (lp5x16, four). Each
contains its SKU, mirrors its power and performance, lists memory packages
matching the SKU's memory, and states no PCB, placement, size, mass or cost:
graphs derives those. The wider SKUs are the lp5x4 SKU with only the memory
interface (and so the die area, transistors and idle power) changed.
"""

from __future__ import annotations

import pytest

from embodied_schemas import check_board_layout, load_board_components, load_compute_products

NODES = ("16nm_tsmc_ffp", "7nm_tsmc_hpc", "12nm_gf_fdx")
#: x16 channels of the memory-width sweep; 4 is the original 64-bit concept.
CHANNELS = (4, 8, 16)
VARIANTS = [(n, c) for n in NODES for c in CHANNELS]


def _module_id(node, ch):
    return f"branes_kpu_t64_module_{node}" if ch == 4 else f"branes_kpu_t64_lp5x{ch}_module_{node}"


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def components():
    return load_board_components()


def _pair(products, node, ch=4):
    return (
        products[_module_id(node, ch)],
        products[f"kpu_t64_32x32_lp5x{ch}_{node}"],
    )


@pytest.mark.parametrize("node, ch", VARIANTS)
def test_module_contains_its_sku(products, node, ch):
    module, chip = _pair(products, node, ch)
    assert module.kind.value == "module"
    assert [(r.id, r.count) for r in module.contains] == [(chip.id, 1)]
    assert not module.dies


@pytest.mark.parametrize("node, ch", VARIANTS)
def test_power_and_performance_mirror_the_sku(products, node, ch):
    module, chip = _pair(products, node, ch)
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


@pytest.mark.parametrize("node, ch", VARIANTS)
def test_memory_package_matches_the_sku(products, components, node, ch):
    module, chip = _pair(products, node, ch)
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


# The JEDEC maximum data rate of each memory type a T64 module states:
# JESD209-5 (LPDDR5) tops out at 6400 MT/s, JESD209-5B (LPDDR5X) at 8533.
JEDEC_MAX_MTPS = {"lpddr5": 6400, "lpddr5x": 8533}


@pytest.mark.parametrize("node, ch", VARIANTS)
def test_the_stated_rate_is_within_the_memory_types_maximum(products, node, ch):
    """The per-pin rate the SKU's bandwidth implies does not exceed what its
    memory type allows: the 16 nm modules once stated LPDDR5 at 8000 MT/s."""
    _, chip = _pair(products, node, ch)
    mem = chip.dies[0].blocks[0].memory
    rate_mtps = mem.memory_bandwidth_gbps * 8 * 1000 / mem.memory_bus_bits
    assert rate_mtps <= JEDEC_MAX_MTPS[mem.memory_type.value] + 0.5, (chip.id, rate_mtps)


@pytest.mark.parametrize("node, ch", VARIANTS)
def test_a_module_has_packages_of_its_type_fast_enough(products, components, node, ch):
    """A module lists packages of its stated memory type, rated at least at its
    stated per-pin rate, so its memory power can be computed (graphs#373)."""
    module, chip = _pair(products, node, ch)
    mem = chip.dies[0].blocks[0].memory
    rate_mtps = mem.memory_bandwidth_gbps * 8 * 1000 / mem.memory_bus_bits
    for r in module.board.components:
        comp = components[r.component_id]
        if comp.memory is None:
            continue
        assert comp.memory.dram_type.value == mem.memory_type.value, (module.id, comp.id)
        assert comp.memory.max_data_rate_mtps >= rate_mtps - 0.5, (module.id, comp.id)
        assert comp.memory.power is not None, (module.id, comp.id)


@pytest.mark.parametrize("node, ch", VARIANTS)
def test_board_is_left_to_graphs(products, components, node, ch):
    module, _ = _pair(products, node, ch)
    assert module.board.pcb is None and not module.board.placements
    assert module.swapc2 is None  # size, mass and cost are derived in graphs (G2)
    errors, warnings = check_board_layout(products, components)
    assert not [e for e in errors if e.startswith(module.id)]
    assert not [w for w in warnings if w.startswith(module.id)]


def test_io_list_is_the_same_across_variants(products):
    """The I/O and the parts are the same on every variant; only the memory
    packages differ: their number follows the width, and their part the
    module's memory type."""
    modules = [products[_module_id(n, c)] for n, c in VARIANTS]
    assert all(m.interfaces == modules[0].interfaces for m in modules)

    def parts(m):
        return [
            (r.component_id, r.count, r.role) if r.role != "main memory" else (None, None, r.role)
            for r in m.board.components
        ]

    assert all(parts(m) == parts(modules[0]) for m in modules)
    assert modules[0].interfaces.camera_csi > 0


@pytest.mark.parametrize("node, ch", [(n, c) for n, c in VARIANTS if c != 4])
def test_wide_sku_changes_only_the_memory_interface(products, node, ch):
    """The 128- and 256-bit SKUs are the lp5x4 SKU with a wider memory
    interface: the same architecture, clocks, profiles and performance;
    memory scaled by the width; a larger die for the extra PHYs, whose
    leakage can raise a TDP but never lower it (graphs#370: a PHY's area,
    and so its leakage, barely shrinks with the node)."""
    base = products[f"kpu_t64_32x32_lp5x4_{node}"]
    wide = products[f"kpu_t64_32x32_lp5x{ch}_{node}"]
    f = ch // 4
    bm, wm = base.dies[0].blocks[0].memory, wide.dies[0].blocks[0].memory
    assert wm.memory_bus_bits == bm.memory_bus_bits * f == 16 * ch
    assert wm.memory_controllers == bm.memory_controllers * f == ch
    assert wm.memory_size_gb == bm.memory_size_gb * f
    assert wm.memory_bandwidth_gbps == bm.memory_bandwidth_gbps * f
    assert wm.memory_type == bm.memory_type
    memory = {"memory_bus_bits", "memory_controllers", "memory_size_gb", "memory_bandwidth_gbps"}
    assert wm.model_dump(exclude=memory) == bm.model_dump(exclude=memory)
    assert wide.performance == base.performance
    watts = {"idle_power_watts", "tdp_watts", "max_power_watts", "min_power_watts"}
    power = watts | {"thermal_profiles"}
    assert wide.power.model_dump(exclude=power) == base.power.model_dump(exclude=power)
    for key in watts:
        assert getattr(wide.power, key) >= getattr(base.power, key), key
    for w, b in zip(wide.power.thermal_profiles, base.power.thermal_profiles, strict=True):
        assert w.model_dump(exclude={"tdp_watts"}) == b.model_dump(exclude={"tdp_watts"})
        assert w.tdp_watts >= b.tdp_watts, w.name
    bd, wd = base.dies[0], wide.dies[0]
    assert wd.die_size_mm2 > bd.die_size_mm2
    assert wd.transistors_billion > bd.transistors_billion
    assert wd.silicon_bin == bd.silicon_bin and wd.clocks == bd.clocks
    die = {"die_size_mm2", "transistors_billion", "blocks", "silicon_bin"}
    assert wd.model_dump(exclude=die) == bd.model_dump(exclude=die)
    block = {"memory"}
    assert wd.blocks[0].model_dump(exclude=block) == bd.blocks[0].model_dump(exclude=block)


@pytest.mark.parametrize("node", NODES)
def test_die_grows_with_the_memory_width(products, node):
    sizes = [products[f"kpu_t64_32x32_lp5x{c}_{node}"].dies[0].die_size_mm2 for c in CHANNELS]
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)
