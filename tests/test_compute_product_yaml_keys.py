"""Every compute-product YAML maps each key once.

PyYAML keeps the last of two equal keys without a word, so a duplicated block can silently drop
one copy (the H200 YAML once carried two ``theoretical_performance`` mappings, #205).
"""

from pathlib import Path

import pytest
import yaml

DATA = (
    Path(__file__).resolve().parents[1] / "src" / "embodied_schemas" / "data" / "compute_products"
)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        seen.add(key)
    return loader.construct_mapping(node, deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)

FILES = sorted(DATA.glob("*/*.yaml"))


def test_the_catalog_is_found():
    assert len(FILES) > 100


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_duplicate_keys(path):
    yaml.load(path.read_text(), Loader=_UniqueKeyLoader)


def test_a_duplicate_key_is_caught():
    with pytest.raises(yaml.constructor.ConstructorError, match="duplicate key 'a'"):
        yaml.load("a: 1\nb: 2\na: 3\n", Loader=_UniqueKeyLoader)
