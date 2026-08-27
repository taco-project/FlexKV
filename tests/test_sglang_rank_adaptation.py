import pytest

from flexkv.common.config import ModelConfig, RankInfo


@pytest.mark.parametrize(
    "kv_dim,num_kv_heads",
    [(2, 8), (1, 1), (1, 8)],
    ids=["plain-mha", "mla", "packed-mha"],
)
def test_effective_tp_rank_always_includes_cp_identity(
    kv_dim: int, num_kv_heads: int
) -> None:
    model_config = ModelConfig(
        kv_dim=kv_dim,
        num_kv_heads=num_kv_heads,
        tp_size=2,
        cp_size=4,
        attn_cp_size=4,
    )

    rank_info = RankInfo(
        model_config=model_config,
        tp_rank=1,
        cp_rank=3,
    )

    assert rank_info.effective_tp_rank == 7
