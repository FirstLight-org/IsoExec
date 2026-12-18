"""``_int64_offsets`` (the vendored GEMMs' ``*_LARGE`` flags): the view's largest element offset, not ``numel``.

For every compact tensor it is exactly upstream's ``numel > 2**31`` (so every launch upstream widened is still
widened, and every compact launch keeps its kernel), and a strided view is widened iff some element's offset
leaves int32.
"""

from __future__ import annotations

import torch

from isoexec.ops.mm.mm_batch_invariant import _int64_offsets


def _meta(shape, stride=None):
    t = torch.empty(shape, device="meta", dtype=torch.bfloat16)
    return t if stride is None else t.as_strided(shape, stride)


def test_compact_tensors_keep_upstreams_rule():
    for shape in [(0,), (1,), (2**31,), (2**31 + 1,), (2, 2**30), (2, 2**30 + 1), (3, 2**15, 2**15),
                  (16, 4096, 576), (128, 8192, 512), (1, 1, 1)]:
        t = _meta(shape)
        assert _int64_offsets(t) == (t.numel() > 2**31), shape


def test_strided_views_follow_the_address_span():
    assert _int64_offsets(_meta((3, 16, 64), (2**30, 64, 1)))  # 3072 elements, span 2**31 + 1023
    assert not _int64_offsets(_meta((2, 16, 64), (2**30, 64, 1)))  # span 2**30 + 1023
    assert _int64_offsets(_meta((32, 64), (2**27, 1)))
    assert not _int64_offsets(_meta((16, 64), (2**27, 1)))
    # MLA's transposed views: [T, H, 192] read as [H, T, 192] (q_nope), [T, H, 576] written as [H, T, 512]
    q = _meta((16, 3, 192), (192, 2**30, 1)).transpose(0, 1)
    assert _int64_offsets(q)
    q = _meta((8192, 128, 576))[..., :512].transpose(0, 1)
    assert not _int64_offsets(q)
    # the trainer's q_nope = q.split((192, 64), -1)[0] of [T, H, 256], T * H in (2**31 / 256, 2**31 / 192)
    q_nope = _meta((65600, 128, 256)).split((192, 64), dim=-1)[0].transpose(0, 1)
    assert q_nope.numel() < 2**31 and _int64_offsets(q_nope)
    assert _int64_offsets(_meta((2**31,), (1,)).as_strided((2, 2), (2**31 - 1, 1)))
    assert not _int64_offsets(_meta((4, 4), (0, 0)))  # broadcast
