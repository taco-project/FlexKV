import numpy as np

from flexkv.common import block


def test_one_prepared_hash_covers_peek_and_shorter_get(monkeypatch):
    original = block.gen_hashes
    calls = []

    def count(tokens, *args):
        calls.append(len(tokens))
        return original(tokens, *args)

    monkeypatch.setattr(block, "gen_hashes", count)
    tokens = np.arange(16, dtype=np.int64)
    prepared = block.PreparedPrefix(tokens, 4, ("model", "scope"))
    entire = prepared.sequence()
    cut = prepared.match(tokens[:10], 4, ["model", "scope"])

    assert cut is not None
    assert cut.num_blocks == 2
    assert cut.namespace_id == entire.namespace_id
    assert np.shares_memory(cut.block_hashes, entire.block_hashes)
    assert prepared.match(tokens, 4, ["model", "scope"]) is entire
    assert prepared.match(tokens, 4, ["other"]) is None
    assert prepared.match(tokens - 1, 4, ["model", "scope"]) is None
    assert calls == [16]
