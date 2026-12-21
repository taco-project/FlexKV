"""Block hashes: FlexKV's token hash chain, the namespace in it, and hashes an
engine names its pages with (e.g. SGLang's SHA-256 chain)."""
import numpy as np
import pytest

from flexkv import c_ext
from flexkv.common import block as block_mod
from flexkv.common.block import SequenceMeta, format_block_hash
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
from flexkv.common.hash_utils import Hasher, gen_hashes
from flexkv.server.request import GetMatchRequest, PutMatchRequest

TPB = 4


def _tokens(n_blocks, extra=0):
    return np.arange(1, n_blocks * TPB + extra + 1, dtype=np.int64)


def _hashes(tokens=None, namespace=None, **kwargs):
    tokens = _tokens(2) if tokens is None else tokens
    return SequenceMeta(tokens, TPB, namespace=namespace, **kwargs).block_hashes


@pytest.fixture(autouse=True)
def scheme(monkeypatch):
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "hash_scheme", "")
    return lambda value: monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "hash_scheme", value)


def test_gen_hashes_chains_blocks_like_the_incremental_hasher():
    tokens = np.arange(1, 4 * TPB + 1, dtype=np.int64)
    h, expected = Hasher(), []
    for b in range(4):
        h.update(tokens[b * TPB:(b + 1) * TPB])
        expected.append(int(h.digest()))
    hashes = gen_hashes(tokens, TPB)
    assert hashes.dtype == np.uint64 and hashes.tolist() == expected
    assert gen_hashes(np.repeat(tokens, 2)[::2], TPB).tolist() == expected
    assert gen_hashes(tokens[:2 * TPB + 1], TPB).tolist() == expected[:2]
    assert gen_hashes(tokens[:TPB - 1], TPB).size == 0
    # int32 tokens read as int64 would hash the neighbouring memory.
    with pytest.raises(TypeError, match="int64"):
        gen_hashes(tokens.astype(np.int32), TPB)


@pytest.mark.parametrize("tokens,out,tpb,error", [
    (np.arange(8, dtype=np.int32), np.zeros(2, np.uint64), TPB, "int64"),
    (np.arange(8), np.zeros(2, np.int64), TPB, "uint64"),
    (np.arange(8), np.zeros(3, np.uint64), TPB, "blocks"),
    (np.repeat(np.arange(8), 2)[::2], np.zeros(2, np.uint64), TPB, "contiguous"),
    (np.arange(8), np.zeros(2, np.uint64), 0, "tokens_per_block"),
])
def test_gen_hashes_numpy_binding_checks_its_buffers(tokens, out, tpb, error):
    with pytest.raises((TypeError, ValueError), match=error):
        c_ext.gen_hashes_numpy(Hasher().hasher, tokens, tpb, out)


def test_namespace_is_part_of_the_hash():
    plain, ns = _hashes(), ["lora1", "salt1", "user1"]
    assert np.array_equal(_hashes(namespace=[]), plain)
    assert SequenceMeta(_tokens(2), TPB, namespace=[]).namespace_id is None
    for other in (["lora2", "salt1", "user1"], ["lora1", "salt2", "user1"],
                  ["lora1", "salt1", "user2"], None):
        assert not np.array_equal(_hashes(namespace=ns), _hashes(namespace=other))
    assert np.array_equal(_hashes(namespace=ns), _hashes(namespace=ns))
    # A prefix keeps its hashes under the same namespace.
    assert np.array_equal(_hashes(_tokens(3), ns)[:2], _hashes(namespace=ns))
    assert (format_block_hash(None), format_block_hash(1), format_block_hash(-1)) == (
        "-", "0x0000000000000001", "0xffffffffffffffff")


def test_caller_hashes_are_used_verbatim_without_the_namespace():
    given = np.array([-1, 7, 2**62], dtype=np.int64)  # signed, as SGLang emits them
    seq = SequenceMeta(_tokens(3), TPB, namespace=["ns"], block_hashes=given)
    assert seq.has_hashes() and seq.block_hashes.dtype == np.uint64
    assert np.array_equal(seq.block_hashes.view(np.int64), given)
    assert seq.get_hash(0) == 2**64 - 1
    # The trailing partial block is never stored, so neither is its hash.
    assert _hashes(_tokens(2, 3), block_hashes=np.arange(10, 14, dtype=np.uint64)).tolist() == [
        10, 11]
    with pytest.raises(ValueError, match="2 entries for 3 blocks"):
        _hashes(_tokens(3), block_hashes=np.array([1, 2]))
    with pytest.raises(TypeError):
        _hashes(_tokens(1), block_hashes=np.array([1.0]))


def test_a_named_hash_scheme_requires_hashes_on_every_request(scheme):
    scheme("sglang-sha256-i64-v1")
    assert block_mod.caller_hashes_required()
    with pytest.raises(ValueError, match="FLEXKV_HASH_SCHEME"):
        _hashes()
    _hashes(block_hashes=np.array([1, 2]))
    assert GetMatchRequest(dp_client_id=0, token_ids=_tokens(1), token_mask=None) \
        .block_hashes is None
    assert int(PutMatchRequest(dp_client_id=0, token_ids=_tokens(1), token_mask=None,
                               block_hashes=np.array([5])).block_hashes[0]) == 5
