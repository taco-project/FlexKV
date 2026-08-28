"""Static regression tests for multi-group CE argument wiring.

The worker module imports torch/native dependencies at runtime, so these tests
inspect its AST and stay runnable on a source-only checkout.
"""

import ast
from pathlib import Path


WORKER_SOURCE = (
    Path(__file__).resolve().parents[1] / "flexkv" / "transfer" / "worker.py"
)


def _attribute_path(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _class_method_node(class_name: str, name: str) -> ast.FunctionDef:
    tree = ast.parse(WORKER_SOURCE.read_text(encoding="utf-8"))
    worker_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    for node in worker_class.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {name!r} not found")


def _method_node(name: str) -> ast.FunctionDef:
    return _class_method_node("tpGPUCPUTransferWorker", name)


def test_multi_group_constructor_forwards_copy_pool_tuning():
    method = _method_node("_init_tp_multi_group")
    constructors = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "TPTransferThreadGroup"
    ]
    assert len(constructors) == 1

    keywords = {kw.arg: _attribute_path(kw.value) for kw in constructors[0].keywords}
    assert keywords["ce_gather_threads"] == (
        "GLOBAL_CONFIG_FROM_ENV.ce_gather_threads"
    )
    assert keywords["ce_gather_nt"] == "GLOBAL_CONFIG_FROM_ENV.ce_gather_nt"
    assert keywords["num_kv_heads"] == "g.num_kv_heads"


def _multi_group_transfer_call() -> ast.Call:
    method = _method_node("_transfer_impl")
    calls = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "tp_group_transfer"
        and len(node.args) > 13
        and isinstance(node.args[4], ast.Subscript)
    ]
    assert len(calls) == 1
    return calls[0]


def test_multi_group_transfer_forwards_canonical_layout_axes():
    call = _multi_group_transfer_call()
    assert isinstance(call.args[11], ast.Subscript)
    assert call.args[11].slice.value == "kv_dim"
    assert isinstance(call.args[12], ast.Subscript)
    assert call.args[12].slice.value == "num_kv_heads"
    assert _attribute_path(call.args[13]) == "self.kv_shared_across_ranks_mode"


def test_multi_group_transfer_preserves_shared_rank_slice_stride():
    """CE tuning must not replace the per-rank CPU offset/stride argument."""
    call = _multi_group_transfer_call()

    cpu_tp_stride = call.args[5]
    assert isinstance(cpu_tp_stride, ast.Subscript)
    assert isinstance(cpu_tp_stride.value, ast.Name)
    assert cpu_tp_stride.value.id == "gp"
    assert isinstance(cpu_tp_stride.slice, ast.Constant)
    assert cpu_tp_stride.slice.value == "cpu_tp_stride"

    # kv_dim controls physical packing, while num_kv_heads controls whether
    # rank-shared placement modes are active.


def test_non_tp_multi_group_transfer_forwards_group_layout_axes():
    """Heterogeneous groups must not inherit the first group's head count."""
    method = _class_method_node("GPUCPUTransferWorker", "_transfer_impl")
    calls = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "transfer_kv_blocks"
        and len(node.args) > 17
        and isinstance(node.args[2], ast.Subscript)
        and node.args[2].slice.value == "gpu_kv_stride"
    ]
    assert len(calls) == 1

    call = calls[0]
    assert call.args[16].slice.value == "kv_dim"
    assert call.args[17].slice.value == "num_kv_heads"
