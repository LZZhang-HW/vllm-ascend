# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the ``VLLM_ASCEND_HISPARSE_PAGED_DRAFT_MTP3`` switch.

The switch decides whether a 3-step MTP draft gets the paged draft decode graph of HiSparse.
``speculator.py`` imports the NPU runtime, so the functions that read the switch are loaded from
their source files by path and run on plain Python values:

- the entry of the switch in ``vllm_ascend/envs.py``;
- ``paged_draft_graph_enabled()``, the gate that reads the switch;
- the ``if`` in ``AscendTargetDependentARSpeculator.__init__`` that enables the graph.
"""

import ast
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ENVS_SOURCE = REPO_ROOT / "vllm_ascend" / "envs.py"
SPECULATOR_SOURCE = (
    REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "spec_decode" / "target_dependent_ar" / "speculator.py"
)
SPECULATOR_CLASS = "AscendTargetDependentARSpeculator"
GATE_FUNCTION = "paged_draft_graph_enabled"
HISPARSE_SFA_MODULE = "vllm_ascend.attention.sfa_hisparse"
SWITCH = "VLLM_ASCEND_HISPARSE_PAGED_DRAFT_MTP3"
VERIFIED_STEPS = 5
OPT_IN_STEPS = 3


def _exec(nodes: list[ast.stmt], namespace: dict, name: str) -> None:
    exec(compile(ast.Module(body=nodes, type_ignores=[]), name, "exec"), namespace)


def _load_envs() -> ModuleType:
    """The real ``envs.py`` as a module object, so ``__getattr__`` resolves the switch."""
    module = ModuleType("envs_under_test")
    exec(compile(ENVS_SOURCE.read_text(encoding="utf-8"), str(ENVS_SOURCE), "exec"), module.__dict__)
    return module


def _speculator_tree() -> ast.Module:
    return ast.parse(SPECULATOR_SOURCE.read_text(encoding="utf-8"), filename=str(SPECULATOR_SOURCE))


def _init_method() -> ast.FunctionDef:
    """``__init__`` of the speculator, as the source defines it."""
    speculator = next(
        node for node in _speculator_tree().body if isinstance(node, ast.ClassDef) and node.name == SPECULATOR_CLASS
    )
    return next(node for node in speculator.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")


class _EnvSwitch:
    """``envs`` as the gate sees it: the real switch, with the number of reads counted.

    Any other attribute fails, so a read of a variable that the gate does not name is an error.
    """

    def __init__(self, read: Callable[[], bool]) -> None:
        self._read = read
        self.reads = 0

    def __getattr__(self, name: str) -> bool:
        if name != SWITCH:
            raise AttributeError(name)
        self.reads += 1
        return self._read()


def _gate() -> tuple[Callable[[int], bool], _EnvSwitch]:
    """``paged_draft_graph_enabled`` with its constants, and the ``envs`` object it reads."""
    tree = _speculator_tree()
    constants = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.startswith("_PAGED_DRAFT_")
    ]
    gate = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == GATE_FUNCTION)
    envs = _EnvSwitch(_load_envs().env_variables[SWITCH])
    namespace: dict = {"envs": envs}
    _exec([*constants, gate], namespace, GATE_FUNCTION)
    return namespace[GATE_FUNCTION], envs


def _init_gate(
    monkeypatch: pytest.MonkeyPatch,
    gate: Callable[[int], bool],
    steps: int,
    hisparse: bool = True,
    cache_dtype: str = "int8",
    method: str = "mtp",
    supported: bool = True,
) -> bool:
    """Run the ``if`` in ``__init__`` that enables the paged draft graph.

    The HiSparse support check is imported inside the ``if``, so it is replaced by a stand-in module
    for the duration of the call.
    """
    gate_if = next(
        node
        for node in ast.walk(_init_method())
        if isinstance(node, ast.If) and f"{GATE_FUNCTION}(self.num_speculative_steps)" in ast.unparse(node)
    )
    stub = ModuleType(HISPARSE_SFA_MODULE)
    stub.supports_hisparse_resident_decode_graph = lambda vllm_config: supported
    monkeypatch.setitem(sys.modules, HISPARSE_SFA_MODULE, stub)
    self = SimpleNamespace(
        speculative_config=SimpleNamespace(method=method),
        num_speculative_steps=steps,
        _enable_hisparse_draft_paged=False,
    )
    hisparse_config = object() if hisparse else None
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=hisparse_config),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
    )
    namespace: dict = {"self": self, "vllm_config": vllm_config, GATE_FUNCTION: gate}
    _exec([gate_if], namespace, "paged draft gate")
    return self._enable_hisparse_draft_paged


@pytest.fixture
def switch(monkeypatch: pytest.MonkeyPatch) -> Callable[[str | None], None]:
    """Set the switch for one test; ``None`` removes it."""

    def set_(value: str | None) -> None:
        if value is None:
            monkeypatch.delenv(SWITCH, raising=False)
        else:
            monkeypatch.setenv(SWITCH, value)

    set_(None)
    return set_


def test_switch_defaults_to_off_and_accepts_only_0_and_1(switch: Callable[[str | None], None]) -> None:
    switch(None)
    assert getattr(_load_envs(), SWITCH) is False
    switch("0")
    assert getattr(_load_envs(), SWITCH) is False
    switch(" 1 ")
    assert getattr(_load_envs(), SWITCH) is True
    switch("maybe")
    with pytest.raises(ValueError, match=SWITCH):
        getattr(_load_envs(), SWITCH)


def test_gate_allows_the_verified_draft_length_without_reading_the_switch(
    switch: Callable[[str | None], None],
) -> None:
    switch(None)
    gate, envs = _gate()
    assert gate(VERIFIED_STEPS) is True
    assert envs.reads == 0


@pytest.mark.parametrize("value", [None, "0"])
def test_gate_keeps_three_steps_on_the_resolver_when_the_switch_is_off(
    switch: Callable[[str | None], None],
    value: str | None,
) -> None:
    switch(value)
    gate, envs = _gate()
    assert gate(OPT_IN_STEPS) is False
    assert envs.reads == 1


def test_gate_allows_three_steps_when_the_switch_is_on(switch: Callable[[str | None], None]) -> None:
    switch("1")
    gate, envs = _gate()
    assert gate(OPT_IN_STEPS) is True
    assert envs.reads == 1


@pytest.mark.parametrize("steps", [1, 2, 4, 6])
def test_gate_rejects_every_other_draft_length_even_with_the_switch(
    switch: Callable[[str | None], None],
    steps: int,
) -> None:
    switch("1")
    gate, _ = _gate()
    assert gate(steps) is False


def test_init_reads_the_draft_length_through_the_gate() -> None:
    source = ast.unparse(_init_method())
    assert f"{GATE_FUNCTION}(self.num_speculative_steps)" in source
    assert "self.num_speculative_steps == 5" not in source


@pytest.mark.parametrize(("value", "enabled"), [(None, False), ("0", False), ("1", True)])
def test_init_enables_the_paged_draft_graph_for_three_steps_only_when_the_switch_is_on(
    monkeypatch: pytest.MonkeyPatch,
    switch: Callable[[str | None], None],
    value: str | None,
    enabled: bool,
) -> None:
    switch(value)
    gate, _ = _gate()
    assert _init_gate(monkeypatch, gate, OPT_IN_STEPS) is enabled


def test_init_enables_the_paged_draft_graph_for_five_steps_without_the_switch(
    monkeypatch: pytest.MonkeyPatch,
    switch: Callable[[str | None], None],
) -> None:
    switch(None)
    gate, _ = _gate()
    assert _init_gate(monkeypatch, gate, VERIFIED_STEPS) is True


@pytest.mark.parametrize(
    "conditions",
    [
        pytest.param({"hisparse": False}, id="no-hisparse-config"),
        pytest.param({"cache_dtype": "fp8"}, id="cache-dtype-not-int8"),
        pytest.param({"method": "dflash"}, id="method-not-mtp"),
        pytest.param({"supported": False}, id="hisparse-graph-not-supported"),
    ],
)
def test_init_keeps_the_resolver_when_the_other_conditions_are_not_met(
    monkeypatch: pytest.MonkeyPatch,
    switch: Callable[[str | None], None],
    conditions: dict,
) -> None:
    switch("1")
    gate, _ = _gate()
    assert _init_gate(monkeypatch, gate, OPT_IN_STEPS, **conditions) is False
