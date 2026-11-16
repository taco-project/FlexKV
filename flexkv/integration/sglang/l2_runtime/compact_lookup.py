"""Compact CPU GET placeholders; graph binding and GPU work stay unchanged.

Only well-formed 1-D int64 IDs with a same-length bool mask use a read-only
zero-stride placeholder. Other inputs retain their exact original NumPy path.
No GPU plan, request, source pin, transfer or completion is cached or skipped.
"""

from .config import Switch

import ast
import inspect
import os
import textwrap
from pathlib import Path
from functools import wraps
import numpy as np

FLAG = Switch("FLEXKV_L2_COMPACT_LOOKUP")


def count_mask(mask):
    if isinstance(mask, np.ndarray) and mask.dtype == np.bool_:
        return int(np.count_nonzero(mask))
    return mask.sum()


def placeholder(token_ids, token_mask):
    if (
        isinstance(token_ids, np.ndarray)
        and token_ids.dtype == np.int64
        and (token_ids.ndim == 1)
        and isinstance(token_mask, np.ndarray)
        and (token_mask.dtype == np.bool_)
        and (token_mask.ndim == 1)
        and (token_ids.shape == token_mask.shape)
    ):
        size = int(np.count_nonzero(token_mask))
        return np.broadcast_to(np.zeros(1, dtype=np.int64), (size,))
    return np.zeros_like(token_ids[token_mask])


def selected_placeholder(engine, token_ids, mask):
    if not FLAG.exists():
        return np.zeros_like(token_ids[mask])
    value = placeholder(token_ids, mask)
    engine._l2_compact_lookup_calls = getattr(engine, "_l2_compact_lookup_calls", 0) + 1
    if value.strides == (0,):
        engine._l2_compact_lookup_logical_bytes = getattr(engine, "_l2_compact_lookup_logical_bytes", 0) + value.nbytes
    return value


def selected_count(mask):
    return count_mask(mask) if FLAG.exists() else mask.sum()


def selected_mask(cache, length, device_length):
    if not FLAG.exists():
        import torch

        mask = torch.zeros(length, dtype=torch.bool)
        mask[device_length:] = True
        return mask
    mask = np.zeros(length, dtype=np.bool_)
    mask[device_length:] = True
    cache._l2_numpy_lookup_masks = getattr(cache, "_l2_numpy_lookup_masks", 0) + 1
    return mask


def rewrite(cls, name, namespace, replacements, extra, source=None):
    current = inspect.unwrap(getattr(cls, name))
    assert not current.__code__.co_freevars, (name, current.__code__.co_freevars)
    if source is None:
        source = textwrap.dedent(inspect.getsource(current))
    tree = ast.parse(source)
    assert len(tree.body) == 1
    tree.body[0].decorator_list = []
    source = ast.unparse(tree)
    for old, new in replacements:
        assert source.count(old) == 1, (name, old)
        source = source.replace(old, new)
    scope = dict(current.__globals__)
    scope.update(extra)
    exec(compile(source, "<compact-lookup-v60:" + name + ">", "exec"), scope)
    modified = scope[name]
    assert modified.__code__.co_argcount == current.__code__.co_argcount
    assert modified.__code__.co_kwonlyargcount == current.__code__.co_kwonlyargcount
    assert not modified.__code__.co_freevars
    for key, value in extra.items():
        if key in current.__globals__:
            assert current.__globals__[key] is value
        current.__globals__[key] = value
    current.__code__ = modified.__code__


def install_engine(module):
    rewrite(
        module.KVTaskEngine,
        "get_match",
        module.__dict__,
        [("np.zeros_like(token_ids[token_mask])", "_compact_placeholder(self, token_ids, token_mask)")],
        dict(_compact_placeholder=selected_placeholder),
    )


def install_connector(module):
    rewrite(
        module.FlexKVConnector,
        "lookup_kv",
        module.__dict__,
        [("int(matched_mask.sum())", "int(_compact_count(matched_mask))")],
        dict(_compact_count=selected_count),
    )


def install_cache(module):
    current = inspect.unwrap(module.FlexKVHybridRadixCache.match_prefix)
    tree = ast.parse(Path(module.__file__).read_text())
    cls = next(v for v in tree.body if isinstance(v, ast.ClassDef) and v.name == "FlexKVHybridRadixCache")
    node = next(v for v in cls.body if isinstance(v, ast.FunctionDef) and v.name == "match_prefix")
    source = ast.unparse(node)
    if "_l2_first_match" in current.__code__.co_names:
        needle = "result = self._inner_cache.match_prefix(params)"
        assert source.count(needle) == 1
        source = source.replace(needle, "result = _l2_first_match(self, params, MatchResult)")
    rewrite(
        module.FlexKVHybridRadixCache,
        "match_prefix",
        module.__dict__,
        [
            (
                "token_mask = torch.zeros(len(token_ids), dtype=torch.bool)\n    token_mask[device_length:] = True",
                "token_mask = _compact_mask(self, len(token_ids), device_length)",
            )
        ],
        dict(_compact_mask=selected_mask),
        source=source,
    )
