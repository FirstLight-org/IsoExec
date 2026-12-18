"""The one-warp-per-row q/k forward against the per-row CTA forward and the oracle, bit for bit.

The plan is chosen once per process (``ISOEXEC_ROPE_SM90_QK_WARP``), so the CTA plan runs in a subprocess.
Shapes: the production per-rank heads (Qwen3.5-35B-A3B TP 8 with interleaved M-RoPE, Qwen3.8-27B TP 2, a
Qwen3 d = 128 full rotation) at decode, mixed and trainer token counts, as q/k column views of one projection.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.attention.rope_sm90 import build_table, qk_norm_rope
from isoexec.ops.attention.rope_sm90 import reference as R

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)
# (hq, hk, d, rot, mrope) per rank
SHAPES = ((2, 1, 256, 64, True), (12, 2, 256, 64, False), (4, 1, 128, 128, False))
TOKENS = (1, 64, 280, 812, 4096)


def _case(hq, hk, d, rot, mrope, t, zc, grad):
    g = torch.Generator(device="cuda").manual_seed(hq * 1000 + t + d + zc)
    proj = (torch.randn(t, (2 * hq + 2 * hk) * d, device="cuda", generator=g) * 3).bfloat16()
    q, k = proj[:, : hq * d].view(t, hq, d), proj[:, hq * d: (hq + hk) * d].view(t, hk, d)
    wq, wk = [(torch.randn(d, device="cuda", generator=g) * 0.2).bfloat16() for _ in range(2)]
    tab = build_table(1e7, rot, 70000, "cuda", mrope_section=(11, 11, 10) if mrope else None,
                      mrope_interleaved=mrope)
    pos = torch.randint(0, 70000, (3, t) if mrope else (t,), device="cuda", generator=g)
    if grad:
        q, k, wq, wk = (v.clone().requires_grad_() for v in (q, k, wq, wk))
    yq, yk = qk_norm_rope(q, k, wq, wk, pos, tab, 1e-6, zero_centered=zc)
    return (q.detach(), k.detach(), wq.detach(), wk.detach(), pos, tab), yq.detach(), yk.detach()


def _all():
    out = {}
    for s in SHAPES:
        for t in TOKENS:
            for zc in (True, False):
                out[(s, t, zc)] = _case(*s, t, zc, False)[1:]
    return out


if __name__ == "__main__":  # the CTA plan's outputs, for the parent test
    torch.save({str(key): v for key, v in _all().items()}, sys.argv[1])
    sys.exit(0)


def test_warp_plan_equals_the_cta_plan_and_the_oracle(tmp_path):
    path = tmp_path / "cta.pt"
    env = dict(os.environ, ISOEXEC_ROPE_SM90_QK_WARP="0")
    subprocess.run([sys.executable, __file__, str(path)], env=env, check=True)
    cta = torch.load(path)
    for s in SHAPES:
        for t in TOKENS:
            for zc in (True, False):
                (q, k, wq, wk, pos, tab), yq, yk = _case(*s, t, zc, False)
                cq, ck = cta[str((s, t, zc))]
                assert bitwise_equal(yq, cq) and bitwise_equal(yk, ck), (s, t, zc)
                rq = R.qk_norm_rope_recipe(q, wq, pos, tab.table, 1e-6, tab.m1, tab.m2, rot=s[3], zero_centered=zc)[0]
                rk = R.qk_norm_rope_recipe(k, wk, pos, tab.table, 1e-6, tab.m1, tab.m2, rot=s[3], zero_centered=zc)[0]
                assert bitwise_equal(yq, rq) and bitwise_equal(yk, rk), (s, t, zc)
                # the trainer's entry point (autograd) and a row's independence from its batch
                _, tq, tk = _case(*s, t, zc, True)
                assert bitwise_equal(tq, yq) and bitwise_equal(tk, yk), (s, t, zc)
                a, b = t // 3, t // 3 + max(1, t // 4)
                pq, pk = qk_norm_rope(q[a:b], k[a:b], wq, wk, pos[..., a:b], tab, 1e-6, zero_centered=zc)
                assert bitwise_equal(pq, yq[a:b]) and bitwise_equal(pk, yk[a:b]), (s, t, zc)
