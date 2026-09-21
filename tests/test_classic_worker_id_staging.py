"""Actual worker/native transfer tests for unregistered shared ID pools."""
import pytest
import torch
from classic_staging_utils import make_fixture,make_op,TransferType,KVCacheLayoutType

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        not getattr(torch.version, "hip", None) or not torch.cuda.is_available(),
        reason="requires ROCm GPU",
    ),
]

@pytest.mark.parametrize('kind,ngpu',[('single',1),('tp',1),('tp',2)])
@pytest.mark.parametrize('ce',[False,True])
@pytest.mark.parametrize('layout',[KVCacheLayoutType.LAYERFIRST,KVCacheLayoutType.BLOCKFIRST])
def test_roundtrip_and_owned_ids(kind,ngpu,ce,layout):
    if torch.cuda.device_count()<ngpu:pytest.skip('insufficient GPUs')
    w,cpu,gpu,shared=make_fixture(kind=kind,ngpu=ngpu,use_ce=ce,layout_type=layout)
    try:
        assert not w._op_buffer_pinned
        assert all(label!='op_buffer' for _,label in w._host_registered)
        # Snapshots from separate operations must own disjoint storage.
        a=make_op(shared,[1,3,6],[7,9,12])
        ids1=w.get_transfer_block_ids(a,stage_ids=True)
        b=make_op(shared,[2,4],[8,10])
        ids2=w.get_transfer_block_ids(b,stage_ids=True)
        shared[0:2].fill_(-999)
        assert ids1[0].tolist()==[1,3,6] and ids1[1].tolist()==[7,9,12]
        assert ids2[0].tolist()==[2,4] and ids2[1].tolist()==[8,10]
        assert all(t.is_pinned() for t in ids1+ids2)
        assert ids1[0].untyped_storage().data_ptr()!=ids2[0].untyped_storage().data_ptr()
        # Mixed direct arrays/shared slots and changing lengths, real H2D/D2H.
        for trial,slots in enumerate([(0,1),(-1,1),(0,-1),(-1,-1)]):
            src=[1,3,6][:3-trial%3];dst=[7,9,12][:len(src)];back=[17,19,22][:len(src)]
            cpu.zero_()
            for g in gpu:
                for t in g:t.zero_()
            for layer in range(4):
                for j,s in enumerate(src):
                    target=cpu[layer,0,s] if layout==KVCacheLayoutType.LAYERFIRST else cpu[s,layer,0]
                    target.fill_(11+layer*17+j+trial)
            for d in range(ngpu):torch.cuda.synchronize(d)
            assert w.launch_transfer(make_op(shared,src,dst,slots=slots))
            for layer in range(4):
                for j,(s,d) in enumerate(zip(src,dst)):
                    expected=cpu[layer,0,s] if layout==KVCacheLayoutType.LAYERFIRST else cpu[s,layer,0]
                    for g in gpu:assert torch.equal(g[layer][0,d].cpu(),expected)
            assert w.launch_transfer(make_op(shared,dst,back,TransferType.D2H,slots))
            for layer in range(4):
                for s,d in zip(src,back):
                    actual=cpu[layer,0,d] if layout==KVCacheLayoutType.LAYERFIRST else cpu[d,layer,0]
                    expected=cpu[layer,0,s] if layout==KVCacheLayoutType.LAYERFIRST else cpu[s,layer,0]
                    assert torch.equal(actual,expected)
            untouched=cpu[:,:,0] if layout==KVCacheLayoutType.LAYERFIRST else cpu[0]
            assert torch.count_nonzero(untouched)==0
        assert w.launch_transfer(make_op(shared,[],[]))
    finally:w.shutdown()
