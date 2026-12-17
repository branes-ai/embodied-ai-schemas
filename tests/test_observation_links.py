"""Typed links from sourced values to the source DB (``observations`` on
``SourcedValue`` / ``SourcedDimensions``), resolved by ``validate_data_integrity``."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from embodied_schemas.loaders import load_compute_products, validate_data_integrity
from embodied_schemas.process_node import DataConfidence
from embodied_schemas.sources import check_observation_links, load_source_db
from embodied_schemas.swapc2 import SourcedDimensions, SourcedValue, ValueBasis

KNOWN = "ti_tda4vm.ball_count@ti_tda4vm_datasheet"
ESTIMATORS = ("silicon_cost_v1", "atp_cost_v1", "package_size_v1", "package_mass_v1")


def _value(**kw) -> SourcedValue:
    return SourcedValue(
        value=1.0,
        basis=ValueBasis.ESTIMATED,
        confidence=DataConfidence.THEORETICAL,
        source="test",
        **kw,
    )


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


@pytest.fixture(scope="module")
def db():
    return load_source_db()


class TestSchema:
    def test_defaults_to_empty_and_is_omitted(self):
        v = _value()
        assert v.observations == []
        assert "observations" not in v.model_dump(exclude_defaults=True)

    @pytest.mark.parametrize(
        "key", ["ti_tda4vm_datasheet", "ti_tda4vm.ball_count", "TI.ball_count@x", "a.b@c d"]
    )
    def test_a_malformed_key_is_refused(self, key):
        with pytest.raises(ValidationError, match="not observation keys"):
            _value(observations=[key])

    def test_a_dotted_subject_and_a_variant_are_keys(self):
        _value(observations=["amkor_fccsp.die_edge.max@amkor_fccsp_ds577"])

    def test_a_duplicate_key_is_refused(self):
        with pytest.raises(ValidationError, match="duplicate"):
            _value(observations=[KNOWN, KNOWN])

    def test_dimensions_carry_links_too(self):
        d = SourcedDimensions(
            length_mm=1,
            width_mm=1,
            height_mm=1,
            basis=ValueBasis.ESTIMATED,
            confidence=DataConfidence.THEORETICAL,
            source="test",
            observations=[KNOWN],
        )
        assert d.observations == [KNOWN]


class TestResolution:
    def test_the_catalog_resolves(self):
        assert validate_data_integrity() == []

    def test_an_unknown_key_is_reported_with_its_path(self, products, db):
        pid = "kpu_t64_32x32_lp5x4_16nm_tsmc_ffp"
        product = products[pid].model_copy(deep=True)
        product.swapc2.weight.mass_g.observations.append("no_such.mass@nowhere")
        errors = check_observation_links({pid: product}, db)
        assert errors == [f"{pid}.swapc2.weight.mass_g: unknown observation 'no_such.mass@nowhere'"]

    def test_a_known_key_passes(self, products, db):
        pid = "kpu_t64_32x32_lp5x4_16nm_tsmc_ffp"
        assert check_observation_links({pid: products[pid]}, db) == []


def _estimated(products):
    for pid, p in products.items():
        sw = p.swapc2
        if sw is None:
            continue
        cost = sw.cost
        for name, v in [
            ("die_cost_usd", cost.die_cost_usd if cost else None),
            ("chip_cost_usd", cost.chip_cost_usd if cost else None),
            ("dimensions_mm", sw.size.dimensions_mm if sw.size else None),
            ("mass_g", sw.weight.mass_g if sw.weight else None),
        ]:
            if v is not None and v.source.startswith(ESTIMATORS):
                yield pid, name, v


class TestEstimatorsLinkTheirInputs:
    def test_every_estimator_value_names_its_observations(self, products):
        found = list(_estimated(products))
        assert len(found) > 60
        missing = [(pid, name) for pid, name, v in found if not v.observations]
        assert missing == []

    def test_the_chip_cost_extends_the_die_cost(self, products):
        for p in products.values():
            cost = p.swapc2.cost if p.swapc2 else None
            if cost and cost.die_cost_usd and cost.chip_cost_usd:
                die, chip = cost.die_cost_usd.observations, cost.chip_cost_usd.observations
                assert chip[: len(die)] == die
                assert chip[-1] == "osat_atp.atp_cost_fraction@cset_2020_ai_chips"

    def test_the_t768_body_cites_the_a100_interposer(self, products):
        dims = products["kpu_t768_16x8_hbm3x16_7nm_tsmc_hpc"].swapc2.size.dimensions_mm
        assert any(k.startswith("nvidia_ga100_package.") for k in dims.observations)
        assert "jedec_hbm3_stack.memory_bus_width@synopsys_2022_hbm3_bulletin" in dims.observations


class TestResolvedValuesKeepTheirLinks:
    def test_combine_unions_the_links_in_order(self):
        from embodied_schemas.swapc2 import combine

        a = _value(observations=[KNOWN, "a.b@c"])
        b = _value(observations=["a.b@c", "d.e@f"])
        assert combine(2.0, [a, b], "a + b").observations == [KNOWN, "a.b@c", "d.e@f"]

    def test_a_kpu_chip_resolves_with_its_package_links(self, products):
        from embodied_schemas.loaders import load_cooling_solutions
        from embodied_schemas.swapc2 import resolve_swapc2

        p = products["kpu_t64_32x32_lp5x4_16nm_tsmc_ffp"]
        r = resolve_swapc2(p, None, load_cooling_solutions(), products)
        assert r.mass_g.observations[: len(p.swapc2.weight.mass_g.observations)] == (
            p.swapc2.weight.mass_g.observations
        )
        assert r.envelope.observations == p.swapc2.size.dimensions_mm.observations
        assert r.envelope_cm3.observations == r.envelope.observations
        assert r.chip_cost_usd.observations == p.swapc2.cost.chip_cost_usd.observations

    def test_the_derived_volume_keeps_the_dimensions_links(self, products):
        p = products["kpu_t64_32x32_lp5x4_16nm_tsmc_ffp"]
        assert p.swapc2.volume_cm3.observations == p.swapc2.size.dimensions_mm.observations
