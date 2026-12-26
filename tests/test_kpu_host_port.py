"""How the host reaches a KPU: ``host_port`` (branes-ai/embodied-ai-soc-generator#206).

A pin-limited die (a shuttle slot's pad ring) cannot route a 32-bit AXI4-Lite bus, so a
KPU names its host port: AXI4-Lite by default, or a UART, SPI or JTAG bridge onto the
same register map. The field is on ``KPUArchitectureBase``, so ``KPUArchitecture`` and
``KPUBlock`` carry it alike.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from embodied_schemas import KPUArchitecture, KPUHostPort, load_kpus
from embodied_schemas.compute_product import KPUBlock


@pytest.fixture(scope="module")
def arch() -> KPUArchitecture:
    kpus = [k for k in load_kpus().values() if k.kpu_architecture is not None]
    assert kpus, "the catalog has a KPU with an architecture"
    return kpus[0].kpu_architecture


def test_the_default_is_axi4_lite(arch: KPUArchitecture) -> None:
    """Every KPU written before the field reads as AXI4-Lite."""
    assert arch.host_port is KPUHostPort.AXI4_LITE
    data = arch.model_dump()
    del data["host_port"]
    assert KPUArchitecture.model_validate(data).host_port is KPUHostPort.AXI4_LITE


@pytest.mark.parametrize("port", ["axi4_lite", "uart", "spi", "jtag"])
def test_each_port_is_valid_and_round_trips(arch: KPUArchitecture, port: str) -> None:
    a = KPUArchitecture.model_validate({**arch.model_dump(), "host_port": port})
    assert a.host_port is KPUHostPort(port)
    assert a.model_dump(mode="json")["host_port"] == port
    assert KPUArchitecture.model_validate_json(a.model_dump_json()) == a


def test_an_unknown_port_is_refused(arch: KPUArchitecture) -> None:
    with pytest.raises(ValidationError, match="host_port"):
        KPUArchitecture.model_validate({**arch.model_dump(), "host_port": "i2c"})


def test_the_block_carries_the_port_both_ways(arch: KPUArchitecture) -> None:
    a = arch.model_copy(update={"host_port": KPUHostPort.JTAG})
    block = KPUBlock.from_architecture(a)
    assert block.host_port is KPUHostPort.JTAG
    assert block.to_architecture().host_port is KPUHostPort.JTAG
