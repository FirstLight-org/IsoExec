"""CPU contract of the DeepGEMM segment-tree GEMMs: which operand sets they serve, and that the row thresholds are package constants (no environment switch). The bits are
GPU-gated (``test_segtree_gpu.py``)."""
import torch

from isoexec.ops.mm.deepgemm_sm100 import segtree


def test_serves_whole_k_blocks_per_segment():
    assert segtree.serves(1280, 4096, 2) and segtree.serves(512, 4096, 1) and segtree.serves(4096, 4096, 8)
    assert not segtree.serves(1280, 4096, 3)        # K not cut evenly
    assert not segtree.serves(1280, 64 * 3, 2)      # a segment is not whole 64-wide K blocks
    assert not segtree.serves(1000, 4096, 2)        # N % 16
    assert not segtree.serves(1280, 4096, 0)


def test_thresholds_are_constants():
    from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops as attn_ops
    from isoexec.ops.moe.router_sm100 import ops as router
    assert attn_ops.SEGTREE_MM_ROWS == 128 and attn_ops.SEGTREE_MM_NARROW_ROWS == 1024
    assert attn_ops.SEGTREE_WOB_ROWS == 16 and attn_ops.ONCHIP_WOB_ROWS >= 1 << 20
    assert router.SEGTREE_ROWS >= 1 << 20                      # the segment-root selection at every row count
    assert not hasattr(segtree, "enabled") and not hasattr(segtree, "ENV")


def test_head_keeps_the_mm_sm100_plans(monkeypatch):
    """The FP32-root logprobs head shares the composition's ``linear`` but never takes the decode segment trees."""
    from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops as attn_ops
    from isoexec.ops.logprobs import resolve
    seen = {}

    def fake(a, w, **kw):
        seen.update(kw)
        return a.new_zeros((a.shape[0], w.shape[0]), dtype=torch.float32)
    monkeypatch.setattr(attn_ops, "linear", fake)
    out = resolve._head_fp32_root(torch.zeros(2, 3, 64), torch.zeros(32, 64))
    assert out.shape == (2, 3, 32) and seen == {"root_fp32": True, "decode_tree": False}

def test_single_n_tile_covers_live_width_and_restores_layout(monkeypatch):
    from isoexec.ops.mm.deepgemm_sm100 import ops, jit_warm

    class HostDG:
        def __init__(self):
            self.block = (1, 1)

        def set_block_size_multiple_of(self, value):
            self.block = value

        def einsum(self, equation, x, w, out):
            assert equation == "bhr,hdr->bhd"
            seen.append((x.shape, w.shape, self.block))
            out.copy_(torch.einsum(equation, x.float(), w.float()))

    dg, seen = HostDG(), []
    monkeypatch.setattr(ops, "_dg", lambda: dg)
    monkeypatch.setattr(ops, "_launch", lambda call, **kw: call(dg))
    captured = []
    monkeypatch.setattr(jit_warm, "note", lambda *args, **kw: captured.append(kw))
    for rows in (1, 3):
        for cols in (16, 24, 32, 96, 112):
            x = torch.ones(rows, 128, dtype=torch.bfloat16)
            w = torch.ones(cols, 128, dtype=torch.bfloat16)
            out = torch.empty((2, rows, (cols+31)//32*32), dtype=torch.float32)[:, :, :cols]
            result = segtree.partials(x, w, 2, out=out, single_n_tile=True)
            assert dg.block == (1, 1)
            assert captured[-1]["single_n_tile"]
            assert seen[-1] == ((rows, 2, 64), (2, cols, 64), (512, (cols+31)//32*32))
            assert result.data_ptr() == out.data_ptr()
            assert torch.equal(result, torch.full_like(result, 64))



def test_prebuilt_sweep_keeps_batched_projection_publication_mode(monkeypatch):
    from isoexec.ops.mm.deepgemm_sm100 import jit_warm

    calls = []
    monkeypatch.setattr(segtree, "partials", lambda x, w, groups, **opts: calls.append(opts))
    signature = dict(kind="seg_partials", n=24, k=128, segments=2, noswap=True, single_n_tile=True, stable_weight=False)
    jit_warm._call(signature, 3, {}, "cpu")
    assert calls[-1] == dict(noswap=True, single_n_tile=True, stable_weight=False)
    del signature["stable_weight"]
    jit_warm._call(signature, 3, {}, "cpu")
    assert calls[-1]["stable_weight"] is True
