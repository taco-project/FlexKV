import pytest

from flexkv.common.config import ModelConfig, RankInfo


@pytest.mark.parametrize("use_mla", [False, True])
def test_effective_tp_rank_always_includes_cp_identity(use_mla: bool) -> None:
    model_config = ModelConfig(
        use_mla=use_mla,
        layout_is_mla=use_mla,
        share_kv_across_cp=use_mla,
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
