"""Tests for src/config.py: the configuration loads and holds the project's settings."""

import re
from pathlib import Path

import pytest

from src import __version__
from src.config import PROJECT_ROOT, REQUIRED_SECTIONS, get_path, load_config


def test_config_has_all_sections():
    cfg = load_config()
    for section in REQUIRED_SECTIONS:
        assert section in cfg


def test_key_settings_match_the_project():
    cfg = load_config()
    assert cfg["project"]["seed"] == 42
    assert cfg["split"]["test_size"] == 0.2
    assert cfg["cv"]["n_splits"] == 5
    assert cfg["scoring"]["primary"] == "roc_auc"


def test_leakage_columns_include_the_target_source():
    cfg = load_config()
    assert cfg["data"]["target"]["source_column"] in cfg["data"]["drop_columns"]["leakage"]


def test_column_groups_do_not_overlap():
    feats = load_config()["features"]
    groups = [feats["numerical"], feats["stage"], list(feats["ordinal"]), feats["nominal"], feats["binary"]]
    names = [col for group in groups for col in group]
    assert len(names) == len(set(names))


def test_paths_are_absolute_and_inside_the_project():
    for key in ("raw_data", "processed_data", "models_dir"):
        path = get_path(key)
        assert path.is_absolute()
        assert PROJECT_ROOT in path.parents


def test_load_config_returns_an_independent_copy():
    first = load_config()
    first["project"]["seed"] = 0
    assert load_config()["project"]["seed"] == 42


def test_missing_section_is_reported(tmp_path: Path):
    bad = tmp_path / "config.yaml"
    bad.write_text("project:\n  seed: 42\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(bad)


def test_the_code_and_the_package_have_the_same_version():
    assert f'version = "{__version__}"' in (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_every_link_of_the_documentation_leads_to_a_file():
    pages = [PROJECT_ROOT / "README.md", *(PROJECT_ROOT / "docs").rglob("*.md")]
    broken = [f"{page.name}: {link}" for page in pages
              for link in re.findall(r"\]\((?!http)([^)#]+)\)", page.read_text(encoding="utf-8"))
              if not (page.parent / link).exists()]
    assert not broken
