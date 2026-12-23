"""The legacy catalogs' READMEs (#4): ``data/{cpus,gpus,npus,chips}/README.md``.

Each README marks its directory deprecated and lists where every legacy file went.

1. Every legacy YAML in the directory is listed exactly once, and every listed file exists.
2. Every ComputeProduct a row names exists.
3. Every row names at least one ComputeProduct, or is marked '—' and says why the file was not
   migrated.

READMEs are read as UTF-8 (the '—' marker is not ASCII) and paths compared with '/', so the
checks do not depend on the platform.
"""

import re
from pathlib import PurePath

import pytest

from embodied_schemas.loaders import get_data_dir, load_compute_products

LEGACY = ["cpus", "gpus", "npus", "chips"]
ROW = re.compile(r"^\| `(?P<file>[^`]+)` \| (?P<ids>[^|]*) \| (?P<note>[^|]*) \|$")


@pytest.fixture(scope="module")
def products():
    return load_compute_products()


def _readme(sub: str) -> str:
    return (get_data_dir() / sub / "README.md").read_text(encoding="utf-8")


def _rows(sub: str) -> list[dict[str, str]]:
    text = _readme(sub)
    return [m.groupdict() for line in text.splitlines() if (m := ROW.match(line))]


def _catalog_path(path: PurePath, root: PurePath) -> str:
    """A legacy file's path as the README writes it: relative, with '/' on every platform."""
    return path.relative_to(root).as_posix()


def _legacy_files(sub: str) -> list[str]:
    root = get_data_dir() / sub
    return sorted(_catalog_path(p, root) for p in root.rglob("*.yaml"))


def _row_problem(row: dict[str, str]) -> str | None:
    """Why a row is incomplete, or None: it names a product, or is '—' with a reason."""
    ids = re.findall(r"`([^`]+)`", row["ids"])
    if ids:
        return None
    if row["ids"].strip() != "—":
        return "names no product and is not marked '—'"
    note = row["note"].strip()
    if not note.startswith("not migrated: ") or len(note) <= len("not migrated: ") + 10:
        return "is marked '—' but does not say why it was not migrated"
    return None


@pytest.mark.parametrize("sub", LEGACY)
def test_readme_marks_the_directory_deprecated(sub):
    text = _readme(sub)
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
def test_every_row_names_a_product_or_says_why_not(sub):
    for row in _rows(sub):
        assert _row_problem(row) is None, (row["file"], _row_problem(row))


@pytest.mark.parametrize(
    "ids, note, complete",
    [
        ("`intel_core_ultra_7_155h`", "", True),
        ("—", "not migrated: no vendor document states its figures", True),
        ("", "", False),  # neither a product nor a reason
        ("—", "", False),
        ("—", "migrated later", False),
    ],
)
def test_row_check_rejects_rows_with_neither_product_nor_reason(ids, note, complete):
    row = {"file": "intel/npu_meteor_lake.yaml", "ids": ids, "note": note}
    assert (_row_problem(row) is None) is complete


def test_catalog_paths_use_forward_slashes_on_windows():
    from pathlib import PureWindowsPath

    root = PureWindowsPath(r"C:\pkg\data\chips")
    path = PureWindowsPath(r"C:\pkg\data\chips\amd\hawk_point_8845hs.yaml")
    assert _catalog_path(path, root) == "amd/hawk_point_8845hs.yaml"
