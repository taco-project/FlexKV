import numpy as np

from flexkv.common import block


def test_retry_reuses_full_and_shorter_keys_and_rechecks_contents(monkeypatch):
    cache = block.RetryPrefixCache(min_tokens=4)
    tokens = np.arange(19, dtype=np.int64)
    calls = []
    generate = block.gen_hashes

    def count(array, *args):
        calls.append(len(array))
        return generate(array, *args)

    monkeypatch.setattr(block, "gen_hashes", count)
    initial = cache.match("req", tokens, 4, ["one"])
    assert initial.length == 16
    assert cache.match("req", tokens.copy(), 4, ["one"]) is initial
    short = cache.match("req", tokens[:11], 4, ["one"])
    np.testing.assert_array_equal(short.block_hashes, initial.block_hashes[:2])
    assert calls == [16]

    tokens[3] += 1
    updated = cache.match("req", tokens, 4, ["one"])
    assert updated.token_ids[3] != initial.token_ids[3]
    assert not np.array_equal(updated.block_hashes, initial.block_hashes)
    for page, ns in [(4, ["two"]), (8, ["one"])]:
        result = cache.match("req", tokens, page, ns)
        expected = block.SequenceMeta(tokens[:16], page, ns)
        np.testing.assert_array_equal(result.block_hashes, expected.block_hashes)


def test_retry_limits_and_lru():
    ids = np.arange(8, dtype=np.int64)
    cache = block.RetryPrefixCache(max_bytes=160, min_tokens=4)
    assert cache.match("empty", ids[:2], 4, None) is None
    assert cache.match("huge", np.arange(256), 4, None) is None
    first = cache.match("a", ids, 4, None)
    second = cache.match("b", ids, 4, None)
    assert cache.match("a", ids, 4, None) is first
    cache.match("c", ids, 4, None)
    assert cache.match("a", ids, 4, None) is first
    assert cache.match("b", ids, 4, None) is not second
    assert cache._bytes == 160
