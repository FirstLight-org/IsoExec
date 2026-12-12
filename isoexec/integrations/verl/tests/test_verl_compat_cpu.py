"""verl_module resolves verl's reorganized module paths and never hides a real import error."""

import sys
from types import ModuleType

import pytest

from isoexec.integrations.verl import _compat


def _package(monkeypatch, name):
    module = ModuleType(name)
    module.__path__ = []
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_current_location_wins(monkeypatch):
    monkeypatch.setitem(_compat.MODULES, "probe", ("_cmp_new.mod", "_cmp_old.mod"))
    _package(monkeypatch, "_cmp_new")
    new = ModuleType("_cmp_new.mod")
    monkeypatch.setitem(sys.modules, "_cmp_new.mod", new)
    assert _compat.verl_module("probe") is new


def test_falls_back_to_previous_location(monkeypatch):
    monkeypatch.setitem(_compat.MODULES, "probe", ("_cmp_missing.mod", "_cmp_old.mod"))
    _package(monkeypatch, "_cmp_old")
    old = ModuleType("_cmp_old.mod")
    monkeypatch.setitem(sys.modules, "_cmp_old.mod", old)
    assert _compat.verl_module("probe") is old


def test_missing_dependency_is_not_hidden(monkeypatch, tmp_path):
    (tmp_path / "_cmp_dep.py").write_text("import _cmp_no_such_dependency\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(_compat.MODULES, "probe", ("_cmp_dep", "_cmp_old_absent"))
    with pytest.raises(ModuleNotFoundError) as error:
        _compat.verl_module("probe")
    assert error.value.name == "_cmp_no_such_dependency"


def test_neither_location(monkeypatch):
    monkeypatch.setitem(_compat.MODULES, "probe", ("_cmp_a.mod", "_cmp_b.mod"))
    with pytest.raises(ModuleNotFoundError, match="verl provides none of"):
        _compat.verl_module("probe")


@pytest.mark.parametrize("key", sorted(_compat.MODULES))
def test_every_key_resolves_in_installed_verl(key):
    pytest.importorskip("verl")
    if key.startswith(("megatron", "mcore")):
        pytest.importorskip("megatron.core")
    if key.startswith(("vllm", "bucketed")):
        pytest.importorskip("vllm")
    assert _compat.verl_module(key) is not None
