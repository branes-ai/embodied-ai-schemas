"""The KPU die's on-die host (user design, 2026-12-15).

Every KPU die carries the processor that runs the OS: an Andes AX46MPV RISC-V multicore
with 1024-bit vectors, plus an AnDLA I370 deep-learning accelerator beside the KPU tiles.
They cooperate with the tiles through shared memory, messages and resource credits, as an
Orin's or IQ8275's CPU does with its accelerators, so they share the KPU's DRAM. The
configuration scales with the SKU:

    H64, T64 (x4, x8, x16)   4 cores    512 MACs
    T128                     8 cores   1024 MACs
    T256, T512, T768        16 cores   2048 MACs

Andes states up to 16 cores per cluster and 32 to 2048 MACs (data/sources/documents.yaml:
andes_2024_ax46mpv_announcement, andes_2026_andla_i370_v2). It publishes no area, so the
host's silicon_bin blocks are estimates: 25 Mtx per core plus 5 of cluster logic, 64 KiB L1
and 256 KiB L2 per core, 0.012 Mtx per MAC plus 4 of control, and MACs / 4 KiB of local
memory, the SRAM at the die's 0.052 Mtx/KiB. Die area, transistors and leakage follow from
them through graphs' KPU SKU generator.
"""

from __future__ import annotations

import pytest

from embodied_schemas import CPUBlock, KPUBlock, NPUBlock, load_compute_products
from embodied_schemas.sources import load_source_db

PRODUCTS = load_compute_products()
DB = load_source_db()
KPU_IDS = sorted(p for p, c in PRODUCTS.items() if p.startswith("kpu_"))
HOST_BLOCKS = ("host_cpu", "host_cpu_sram", "andla_i370", "andla_sram")


def expected(pid: str) -> tuple[int, int]:
    if pid.startswith(("kpu_h64", "kpu_t64_")):
        return 4, 512
    if pid.startswith("kpu_t128"):
        return 8, 1024
    return 16, 2048


def _blocks(pid: str):
    die = PRODUCTS[pid].dies[0]
    kpu = [b for b in die.blocks if isinstance(b, KPUBlock)]
    cpu = [b for b in die.blocks if isinstance(b, CPUBlock)]
    npu = [b for b in die.blocks if isinstance(b, NPUBlock)]
    return die, kpu, cpu, npu


def test_every_kpu_sku_is_covered():
    assert len(KPU_IDS) == 20


@pytest.mark.parametrize("pid", KPU_IDS)
def test_one_host_beside_the_kpu(pid):
    die, kpu, cpu, npu = _blocks(pid)
    assert len(kpu) == len(cpu) == len(npu) == 1
    assert isinstance(die.blocks[0], KPUBlock)  # graphs reads the KPU block first


@pytest.mark.parametrize("pid", KPU_IDS)
def test_the_configuration_follows_the_sku(pid):
    cores, macs = expected(pid)
    _, _, (cpu,), (npu,) = _blocks(pid)
    assert cpu.total_effective_cores == cpu.max_concurrent_threads == cores
    (cluster,) = cpu.core_clusters
    (limit,) = DB.find(subject="andes_ax46mpv", quantity="cpu_cores")
    assert cluster.num_cores == cores and limit.value_min <= cores <= limit.value_max
    assert cpu.simd_width_lanes == 1024 // 32
    assert [f.isa_extension.value for f in cluster.compute_fabrics] == ["rvv"]
    (fabric,) = npu.compute_fabrics
    (mac_range,) = DB.find(subject="andes_andla_i370", quantity="mac_units")
    assert fabric.ops_per_unit_per_clock["int8"] == 2 * macs
    assert mac_range.value_min <= macs <= mac_range.value_max


@pytest.mark.parametrize("pid", KPU_IDS)
def test_the_host_shares_the_kpu_memory(pid):
    _, (kpu,), (cpu,), (npu,) = _blocks(pid)
    km, cm, nm = kpu.memory, cpu.memory, npu.memory
    assert (cm.memory_type, cm.memory_size_gb, cm.memory_bus_bits, cm.memory_bandwidth_gbps) == (
        km.memory_type,
        km.memory_size_gb,
        km.memory_bus_bits,
        km.memory_bandwidth_gbps,
    )
    assert (nm.external_dram_type, nm.external_dram_size_gb, nm.external_dram_bandwidth_gbps) == (
        km.memory_type,
        km.memory_size_gb,
        km.memory_bandwidth_gbps,
    )


@pytest.mark.parametrize("pid", KPU_IDS)
def test_the_host_silicon_is_in_the_die(pid):
    """The estimate, block by block, and on the uncore rail where the die has domains."""
    cores, macs = expected(pid)
    die, (kpu,), _, _ = _blocks(pid)
    mtx = {b.name: b.transistor_source.mtx for b in die.silicon_bin.blocks}
    assert mtx["host_cpu"] == pytest.approx(25 * cores + 5)
    assert mtx["host_cpu_sram"] == pytest.approx(round(cores * 320 * 0.052, 1))
    assert mtx["andla_i370"] == pytest.approx(round(0.012 * macs + 4, 1))
    assert mtx["andla_sram"] == pytest.approx(round(macs / 4 * 0.052, 1))
    assert all("Estimate" in b.notes for b in die.silicon_bin.blocks if b.name in HOST_BLOCKS)
    if kpu.power_domains:
        (uncore,) = [d for d in kpu.power_domains if d.domain_id == "uncore"]
        assert set(HOST_BLOCKS) <= set(uncore.members)


@pytest.mark.parametrize("pid", KPU_IDS)
def test_the_die_holds_the_host_transistors(pid):
    """The die's transistor count includes the host: never less than its blocks."""
    die = PRODUCTS[pid].dies[0]
    host = sum(b.transistor_source.mtx for b in die.silicon_bin.blocks if b.name in HOST_BLOCKS)
    assert die.transistors_billion * 1000 > host
