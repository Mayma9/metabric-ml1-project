"""Tests of dvc.yaml: a forgotten input would make `dvc repro` skip a stage that should run again."""

import ast

import pytest
import yaml

from src.config import PROJECT_ROOT, load_config

STAGES = yaml.safe_load((PROJECT_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]


def name_of(entry):
    """An output is written `path` or `path: {cache: false}`."""
    return entry if isinstance(entry, str) else next(iter(entry))


def imported_files(module, found=None):
    """The files of src/ used by a module, directly or through another module."""
    found = set() if found is None else found
    path = PROJECT_ROOT / (module.replace(".", "/") + ".py")
    if not path.exists() or path in found:
        return found
    found.add(path)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("src."):
            imported_files(node.module, found)
    return found


@pytest.mark.parametrize("stage", STAGES)
def test_every_script_used_by_a_stage_is_a_dependency(stage):
    module = STAGES[stage]["cmd"].removeprefix("python -m ")
    declared = [PROJECT_ROOT / dep for dep in STAGES[stage]["deps"]]
    forgotten = [f for f in imported_files(module) if not any(f == d or d in f.parents for d in declared)]
    assert not forgotten


@pytest.mark.parametrize("stage", STAGES)
def test_the_parameters_exist_in_the_configuration(stage):
    for key in STAGES[stage]["params"][0]["configs/config.yaml"]:
        value = load_config()
        for part in key.split("."):
            value = value[part]      # KeyError if the section was renamed


def test_each_stage_uses_files_made_before_it():
    made = {"data/raw/METABRIC_RNA_Mutation.csv"}
    for stage in STAGES.values():
        files = {d for d in stage["deps"] if not d.startswith("src")}
        assert files <= made
        made |= {name_of(out) for out in stage.get("outs", []) + stage.get("metrics", [])}
