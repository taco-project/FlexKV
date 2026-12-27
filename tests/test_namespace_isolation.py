import pytest
import numpy as np

from flexkv.common.block import (
    SequenceMeta,
    format_block_hash,
)


class TestNamespace:
    def test_block_hash_format_is_fixed_width_unsigned_hex(self):
        assert format_block_hash(None) == "-"
        assert format_block_hash(1) == "0x0000000000000001"
        assert format_block_hash(-1) == "0xffffffffffffffff"

    def test_different_namespace_different_hash(self):
        tokens_per_block = 4
        token_ids = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
        
        # Create sequences with different namespace
        seq_a = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=["namespace_a"]
        )
        seq_b = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=["namespace_b"]
        )
        seq_none = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=None
        )

        assert not np.array_equal(seq_a.block_hashes, seq_b.block_hashes), \
            "Different namespace should produce different hashes"
        assert not np.array_equal(seq_a.block_hashes, seq_none.block_hashes), \
            "Namespace should affect hash calculation"
        assert not np.array_equal(seq_b.block_hashes, seq_none.block_hashes), \
            "Namespace should affect hash calculation"
    
    def test_same_namespace_same_hash(self):
        """Test that same namespace produces same hashes."""
        tokens_per_block = 4
        token_ids = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
        namespace = ["test_namespace"]
        
        # Create two sequences with same tokens and namespace
        seq1 = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=namespace
        )
        seq2 = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=namespace
        )

        assert np.array_equal(seq1.block_hashes, seq2.block_hashes), \
            "Same tokens with same namespace should produce same hashes"

        assert seq1.namespace_id == seq2.namespace_id, \
            "Same namespace should produce same namespace_id"
    
    def test_empty_namespace(self):
        """Test that empty namespace is treated the same as None."""
        tokens_per_block = 4
        token_ids = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
        
        seq_empty = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=[]
        )
        seq_none = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=None
        )
        seq_named = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=["namespace"]
        )

        assert np.array_equal(seq_empty.block_hashes, seq_none.block_hashes), \
            "Empty namespace should be the same as None"
        assert seq_empty.namespace_id is None and seq_none.namespace_id is None, \
            "Empty/None namespace should have None namespace_id"

        assert not np.array_equal(seq_empty.block_hashes, seq_named.block_hashes), \
            "Empty/None namespace should be different from named namespace"
        assert seq_named.namespace_id is not None, \
            "Named namespace should have non-None namespace_id"
    
    def test_prefix_matching_with_namespace(self):
        """Test that prefix matching works correctly with namespace."""
        tokens_per_block = 4
        prefix_tokens = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
        full_tokens = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=np.int64)
        namespace = ["test_namespace"]
        
        seq_prefix = SequenceMeta(
            token_ids=prefix_tokens,
            tokens_per_block=tokens_per_block,
            namespace=namespace
        )
        seq_full = SequenceMeta(
            token_ids=full_tokens,
            tokens_per_block=tokens_per_block,
            namespace=namespace
        )

        assert np.array_equal(
            seq_prefix.block_hashes,
            seq_full.block_hashes[:len(seq_prefix.block_hashes)]
        ), "Prefix hashes should match when namespace is the same"
    
    def test_multi_element_namespace(self):
        """Test namespace with multiple elements (e.g., lora_id, cache_salt, namespace_info)."""
        tokens_per_block = 4
        token_ids = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)

        ns_full = ["lora1", "salt1", "user_ns1"]
        ns_diff_lora = ["lora2", "salt1", "user_ns1"]
        ns_diff_salt = ["lora1", "salt2", "user_ns1"]
        ns_diff_user = ["lora1", "salt1", "user_ns2"]
        
        seq_full = SequenceMeta(token_ids=token_ids, tokens_per_block=tokens_per_block, namespace=ns_full)
        seq_diff_lora = SequenceMeta(token_ids=token_ids, tokens_per_block=tokens_per_block, namespace=ns_diff_lora)
        seq_diff_salt = SequenceMeta(token_ids=token_ids, tokens_per_block=tokens_per_block, namespace=ns_diff_salt)
        seq_diff_user = SequenceMeta(token_ids=token_ids, tokens_per_block=tokens_per_block, namespace=ns_diff_user)

        assert not np.array_equal(seq_full.block_hashes, seq_diff_lora.block_hashes), \
            "Different lora_id should produce different hashes"
        assert not np.array_equal(seq_full.block_hashes, seq_diff_salt.block_hashes), \
            "Different cache_salt should produce different hashes"
        assert not np.array_equal(seq_full.block_hashes, seq_diff_user.block_hashes), \
            "Different user namespace should produce different hashes"
    
    def test_namespace_id_generation(self):
        """Test that namespace_id is correctly generated from namespace."""
        tokens_per_block = 4
        token_ids = np.array([1, 2, 3, 4], dtype=np.int64)

        seq_with_ns = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=["test"]
        )
        assert seq_with_ns.namespace_id is not None, \
            "Sequence with namespace should have namespace_id"

        seq_without_ns = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=None
        )
        assert seq_without_ns.namespace_id is None, \
            "Sequence without namespace should have None namespace_id"

        seq_same_ns = SequenceMeta(
            token_ids=token_ids,
            tokens_per_block=tokens_per_block,
            namespace=["test"]
        )
        assert seq_with_ns.namespace_id == seq_same_ns.namespace_id, \
            "Same namespace should produce same namespace_id"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _hashes(namespace):
    token_ids = np.arange(1, 9, dtype=np.int64)
    return SequenceMeta(token_ids=token_ids, tokens_per_block=4,
                        namespace=namespace).block_hashes


def test_namespace_component_boundaries_are_unambiguous():
    assert not np.array_equal(_hashes(["a\x00b"]), _hashes(["a", "b"]))
    assert not np.array_equal(_hashes(["ab", ""]), _hashes(["a", "b"]))


def test_lora_salt_and_user_namespace_never_coincide():
    from flexkv.integration.namespace import build_namespace
    adapter = build_namespace(lora="X")
    salted = build_namespace(salt="X")
    user = build_namespace(user=["X"])
    assert len({tuple(adapter), tuple(salted), tuple(user)}) == 3
    assert not np.array_equal(_hashes(adapter), _hashes(salted))
    assert not np.array_equal(_hashes(adapter), _hashes(user))
    assert not np.array_equal(_hashes(salted), _hashes(user))
    assert build_namespace() is None


def test_unscoped_tokens_cannot_spell_out_a_namespace():
    """A request without a namespace that sends the namespace's encoded bytes
    as token ids must not land on that namespace's block hashes."""
    tokens_per_block = 4
    namespace = ["salt:abc"]  # 4-byte length + 8 bytes: a whole number of blocks
    encoded = len(namespace[0]).to_bytes(4, "little") + namespace[0].encode()
    assert len(encoded) % tokens_per_block == 0
    victim_tokens = np.arange(100, 108, dtype=np.int64)
    victim = SequenceMeta(victim_tokens, tokens_per_block, namespace).block_hashes
    spoof_tokens = np.concatenate(
        [np.frombuffer(encoded, dtype=np.uint8).astype(np.int64), victim_tokens])
    spoof = SequenceMeta(spoof_tokens, tokens_per_block, None).block_hashes
    skip = len(encoded) // tokens_per_block
    assert not np.array_equal(spoof[skip:], victim)


def _vllm_request(lora_name=None, cache_salt=None, namespace_info=None):
    from types import SimpleNamespace
    lora = SimpleNamespace(lora_name=lora_name) if lora_name is not None else None
    return SimpleNamespace(lora_request=lora, cache_salt=cache_salt,
                           namespace_info=namespace_info)


def test_vllm_cache_salt_cannot_reach_a_lora_adapters_blocks():
    pytest.importorskip("vllm")
    from flexkv.integration.vllm.vllm_v1_adapter import FlexKVSchedulerConnector
    connector = object.__new__(FlexKVSchedulerConnector)

    adapter = connector._extract_namespace(_vllm_request(lora_name="X"))
    salted = connector._extract_namespace(_vllm_request(cache_salt="X"))
    user = connector._extract_namespace(_vllm_request(namespace_info="X"))
    assert len({tuple(adapter), tuple(salted), tuple(user)}) == 3
    assert not np.array_equal(_hashes(adapter), _hashes(salted))
    assert not np.array_equal(_hashes(adapter), _hashes(user))
    assert not np.array_equal(_hashes(salted), _hashes(user))
    assert connector._extract_namespace(_vllm_request()) is None


def _vllm_lora_request(name, path, version=None):
    from types import SimpleNamespace
    lora = SimpleNamespace(lora_name=name, lora_path=path, lora_version=version)
    return SimpleNamespace(lora_request=lora, cache_salt=None, namespace_info=None)


def test_vllm_lora_path_and_version_separate_blocks():
    """vLLM keys LoRA KV by the adapter's name, path and version: a name
    re-pointed at another path, or new weights loaded in place under the same
    name and path, must not reach KV computed with the old weights."""
    pytest.importorskip("vllm")
    from flexkv.integration.vllm.vllm_v1_adapter import FlexKVSchedulerConnector
    connector = object.__new__(FlexKVSchedulerConnector)

    base = connector._extract_namespace(_vllm_lora_request("sql", "/a/v1"))
    moved = connector._extract_namespace(_vllm_lora_request("sql", "/a/v2"))
    reloaded = connector._extract_namespace(_vllm_lora_request("sql", "/a/v1", "w1"))
    assert base == connector._extract_namespace(_vllm_lora_request("sql", "/a/v1"))
    assert not np.array_equal(_hashes(base), _hashes(moved))
    assert not np.array_equal(_hashes(base), _hashes(reloaded))


def test_negative_leading_token_cannot_reach_a_namespace():
    """If an engine passes negative token ids through, a request without a
    namespace must still not reproduce a namespaced hash stream."""
    from flexkv.common.block import hash_token
    namespace = ["salt:abc"]
    encoded = len(namespace[0]).to_bytes(4, "little") + namespace[0].encode()
    victim_tokens = np.arange(100, 108, dtype=np.int64)
    spoof_tokens = np.concatenate([
        [-1], np.frombuffer(encoded, dtype=np.uint8).astype(np.int64), victim_tokens])
    assert hash_token(spoof_tokens, None) != hash_token(victim_tokens, namespace)


def test_shorter_namespace_cannot_absorb_extra_component_from_tokens():
    """A request with a prefix of another namespace must not reproduce its
    hash stream by placing the missing component's encoded bytes in token_ids."""
    from flexkv.common.block import hash_token
    tokens_per_block = 16
    extra = b"salt:tenantB"
    encoded = len(extra).to_bytes(4, "little") + extra
    assert len(encoded) % tokens_per_block == 0
    victim_tokens = np.arange(1000, 1064, dtype=np.int64)
    spoof_tokens = np.concatenate([
        np.frombuffer(encoded, dtype=np.uint8).astype(np.int64), victim_tokens])

    assert (hash_token(spoof_tokens, ["lora:sql"])
            != hash_token(victim_tokens, ["lora:sql", "salt:tenantB"]))

    victim = SequenceMeta(victim_tokens, tokens_per_block,
                          ["lora:sql", "salt:tenantB"]).block_hashes
    spoof = SequenceMeta(spoof_tokens, tokens_per_block, ["lora:sql"]).block_hashes
    skip = len(encoded) // tokens_per_block
    assert not np.array_equal(spoof[skip:], victim)


def test_non_negative_unscoped_hashes_are_unchanged():
    tokens = np.arange(1, 9, dtype=np.int64)
    meta = SequenceMeta(tokens, 4, None)
    from flexkv.common.hash_utils import Hasher, gen_hashes
    assert np.array_equal(meta.block_hashes, gen_hashes(tokens, 4, Hasher()))
