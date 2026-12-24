"""The legacy GPU / CPU / NPU / chip API is deprecated (RFC 0001 Phase 4, #5).

Each warns with a ``DeprecationWarning`` that names its removal release (1.0.0, Phase 5, #6) and
points to ``load_compute_products()`` / ``ComputeProduct``:

- the loaders ``load_gpus``, ``load_cpus``, ``load_npus`` and ``load_chips``;
- the registry's ``gpus``, ``cpus``, ``npus`` and ``chips`` views, and its legacy queries;
- ``GPUEntry``, ``CPUEntry`` and ``NPUEntry`` imported from the package.

The deprecated ``chips``, ``gpus``, ``cpus`` and ``npus`` constructor keywords and view
assignments still work, and warn. Loading or default-constructing the registry, and importing
the classes from their own modules, does not warn: only the deprecated names do, so a consumer
that has moved off them sees no warnings.
"""

import dataclasses
import importlib
import re
import warnings

import pytest

import embodied_schemas
from embodied_schemas import Registry
from embodied_schemas.loaders import LEGACY_REMOVAL_VERSION
from embodied_schemas.registry import _CATALOGS, CatalogView

REMOVAL = re.escape(f"will be removed in {LEGACY_REMOVAL_VERSION} (#6)")


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(".")[:3])


def test_removal_is_the_next_major_release():
    assert LEGACY_REMOVAL_VERSION == "1.0.0"
    assert _version(embodied_schemas.__version__) < _version(LEGACY_REMOVAL_VERSION)


@pytest.fixture(scope="module")
def registry():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        return Registry.load()


def test_loading_the_registry_does_not_warn(registry):
    """The fixture loads with DeprecationWarning as an error; the views are still filled."""
    assert len(registry._gpus) > 0 and len(registry._cpus) > 0
    assert len(registry._npus) > 0 and len(registry._chips) > 0


def test_the_summary_does_not_warn(registry):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        summary = registry.summary()
    assert summary["gpus"] == len(registry._gpus)


@pytest.mark.parametrize("name", ["load_gpus", "load_cpus", "load_npus", "load_chips"])
def test_legacy_loader_warns(name):
    with pytest.warns(DeprecationWarning, match=rf"{name}\(\) is deprecated .*{REMOVAL}"):
        entries = getattr(embodied_schemas, name)()
    assert entries  # it still loads


@pytest.mark.parametrize("view", ["gpus", "cpus", "npus", "chips"])
def test_legacy_registry_view_warns(registry, view):
    with pytest.warns(DeprecationWarning, match=rf"Registry\.{view} is deprecated .*{REMOVAL}"):
        catalog = getattr(registry, view)
    assert catalog is getattr(registry, f"_{view}")


LEGACY_QUERIES = [
    ("get_gpus_by_vendor", ("nvidia",)),
    ("get_gpus_by_architecture", ("ampere",)),
    ("get_gpus_by_market", ("datacenter",)),
    ("get_gpu_for_hardware", ("nvidia_jetson_orin_nx_16gb",)),
    ("get_hardware_with_gpu", ("nvidia_orin_gpu",)),
    ("get_cpus_by_vendor", ("intel",)),
    ("get_cpus_by_architecture", ("x86_64",)),
    ("get_cpus_by_market", ("desktop",)),
    ("get_cpus_by_socket", ("am5",)),
    ("get_npus_by_vendor", ("hailo",)),
    ("get_npus_by_type", ("discrete",)),
    ("get_npus_by_tops_range", (1.0, 100.0)),
    ("get_npus_by_efficiency", (1.0,)),
    ("get_cpu_architecture_for_cpu", ("intel_core_i7_12700k",)),
    ("get_cpus_for_architecture", ("intel_golden_cove",)),
]


@pytest.mark.parametrize("method, args", LEGACY_QUERIES, ids=[m for m, _ in LEGACY_QUERIES])
def test_legacy_registry_query_warns(registry, method, args):
    with pytest.warns(DeprecationWarning, match=rf"Registry\.{method}\(\) is deprecated"):
        getattr(registry, method)(*args)


def test_every_legacy_query_is_covered():
    """A new query on the legacy views must be deprecated, and listed here, too."""
    legacy = {
        name
        for name in dir(Registry)
        if name.startswith(("get_gpu", "get_cpus", "get_npu", "get_hardware_with_gpu"))
        or name == "get_cpu_architecture_for_cpu"
    }
    assert legacy == {method for method, _ in LEGACY_QUERIES}


def test_a_warning_points_at_the_caller(registry):
    with pytest.warns(DeprecationWarning) as record:
        registry.get_gpus_by_vendor("nvidia")
    assert [w.filename for w in record] == [__file__]


@pytest.mark.parametrize(
    "name, module", [("GPUEntry", "gpu"), ("CPUEntry", "cpu"), ("NPUEntry", "npu")]
)
def test_legacy_class_import_warns_once(monkeypatch, name, module):
    monkeypatch.delitem(embodied_schemas.__dict__, name, raising=False)  # drop the cached class
    with pytest.warns(DeprecationWarning, match=rf"embodied_schemas\.{name} is deprecated") as w:
        exec(f"from embodied_schemas import {name}", {})
    assert len(w) == 1
    own = importlib.import_module(f"embodied_schemas.{module}")
    assert getattr(embodied_schemas, name) is getattr(own, name)


def test_importing_a_legacy_class_from_its_module_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        from embodied_schemas.gpu import GPUEntry  # noqa: F401


def test_an_unknown_attribute_still_raises():
    with pytest.raises(AttributeError, match="no attribute 'no_such_name'"):
        embodied_schemas.no_such_name  # noqa: B018


LEGACY_VIEWS = ["chips", "gpus", "cpus", "npus"]


def test_default_construction_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        registry = Registry()
    assert all(len(getattr(registry, f"_{view}")) == 0 for view in LEGACY_VIEWS)


@pytest.mark.parametrize("view", LEGACY_VIEWS)
def test_legacy_constructor_keyword_still_works_and_warns(view):
    catalog = CatalogView()
    with pytest.warns(DeprecationWarning, match=rf"Registry\({view}=\.\.\.\) is deprecated"):
        registry = Registry(**{view: catalog})
    assert getattr(registry, f"_{view}") is catalog


def test_constructor_keeps_its_positional_order():
    """The catalogs keep the order the dataclass fields gave them: chips is second."""
    hardware, chips = CatalogView(), CatalogView()
    with pytest.warns(DeprecationWarning, match=r"Registry\(chips=\.\.\.\)"):
        registry = Registry(hardware, chips)
    assert registry.hardware is hardware and registry._chips is chips


def test_constructor_takes_every_catalog_by_name():
    views = {name: CatalogView() for name in _CATALOGS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        registry = Registry(**views, _data_dir=None)
    for name, view in views.items():
        attr = f"_{name}" if name in LEGACY_VIEWS else name
        assert getattr(registry, attr) is view


@pytest.mark.parametrize("view", LEGACY_VIEWS)
def test_legacy_view_can_still_be_assigned_and_warns(view):
    registry, catalog = Registry(), CatalogView()
    with pytest.warns(DeprecationWarning, match=rf"Registry\.{view} is deprecated"):
        setattr(registry, view, catalog)
    assert getattr(registry, f"_{view}") is catalog


def test_dataclasses_replace_keeps_every_catalog_and_does_not_warn():
    """``replace()`` passes each field under its own name, the legacy views' private ones too."""
    views = {name: CatalogView() for name in _CATALOGS}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        registry = Registry(**views)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        copy = dataclasses.replace(registry)
        models = CatalogView()
        changed = dataclasses.replace(registry, models=models)
    for name, view in views.items():
        attr = f"_{name}" if name in LEGACY_VIEWS else name
        assert getattr(copy, attr) is view
    assert changed.models is models and changed._gpus is views["gpus"]


@pytest.mark.parametrize("view", LEGACY_VIEWS)
def test_dataclasses_replace_through_a_legacy_keyword(view):
    """``replace(registry, gpus=new)`` passes ``gpus`` and the old ``_gpus``: the new one wins."""
    registry, new = Registry(), CatalogView()
    with pytest.warns(DeprecationWarning, match=rf"Registry\({view}=\.\.\.\) is deprecated"):
        copy = dataclasses.replace(registry, **{view: new})
    assert getattr(copy, f"_{view}") is new
    for other in LEGACY_VIEWS:
        if other != view:
            assert getattr(copy, f"_{other}") is getattr(registry, f"_{other}")


def _line_of(marker: str) -> int:
    """The line in this file that ends with ``# <marker>``."""
    with open(__file__, encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if line.rstrip().endswith(f"# {marker}"):
                return number
    raise AssertionError(marker)


@pytest.mark.parametrize("view", LEGACY_VIEWS)
def test_constructor_and_replace_warnings_point_at_the_callers_line(view):
    """Through ``dataclasses.replace()`` too: past its frames, to the line that called it."""
    registry, new = Registry(), CatalogView()
    with pytest.warns(DeprecationWarning) as direct:
        Registry(**{view: new})  # direct-call
    with pytest.warns(DeprecationWarning) as replaced:
        dataclasses.replace(registry, **{view: new})  # replace-call
    for record, marker in ((direct, "direct-call"), (replaced, "replace-call")):
        assert [(w.filename, w.lineno) for w in record] == [(__file__, _line_of(marker))]
