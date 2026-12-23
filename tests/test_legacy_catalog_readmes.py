"""The legacy catalogs' READMEs (#4): ``data/{cpus,gpus,npus,chips}/README.md``.

Each README marks its directory deprecated and lists where every legacy file went.

1. Every legacy YAML in the directory is listed exactly once, and every listed file exists.
2. Every ComputeProduct a row names exists.
3. A row that names no ComputeProduct says why the file was not migrated.
"""

import re

import pytest

from embodied_schemas.loaders import get_data_dir, load_compute_products

LEGACY = ["cpus", "gpus", "npus", "chips"]
ROW = re.compile(r"^\| `(?P<file>[^`]+)` \| (?P<ids>[^|]*) \| (?P<note>[^|]*) \|$")


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


def _rows(sub: str) -> list[dict[str, str]]:
    text = (get_data_dir() / sub / "README.md").read_text()
    return [m.groupdict() for line in text.splitlines() if (m := ROW.match(line))]


def _legacy_files(sub: str) -> list[str]:
    root = get_data_dir() / sub
    return sorted(str(p.relative_to(root)) for p in root.rglob("*.yaml"))


@pytest.mark.parametrize("sub", LEGACY)
def test_readme_marks_the_directory_deprecated(sub):
    text = (get_data_dir() / sub / "README.md").read_text()
    assert "(deprecated)" in text.splitlines()[0]
    assert "data/compute_products/" in text


@pytest.mark.parametrize("sub", LEGACY)
def test_every_legacy_file_is_listed_once(sub):
    listed = [r["file"] for r in _rows(sub)]
    assert sorted(listed) == _legacy_files(sub)


@pytest.mark.parametrize("sub", LEGACY)
def test_named_products_exist(products, sub):
    for row in _rows(sub):
        for product_id in re.findall(r"`([^`]+)`", row["ids"]):
            assert product_id in products, (row["file"], product_id)


@pytest.mark.parametrize("sub", LEGACY)
def test_unmigrated_files_say_why(sub):
    for row in _rows(sub):
        if row["ids"].strip() == "—":
            assert row["note"].startswith("not migrated: "), row["file"]
            assert len(row["note"]) > len("not migrated: ") + 10, row["file"]
