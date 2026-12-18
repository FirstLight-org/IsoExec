"""FLA's chunk VJP (the vendored 0.5.2 backward the native recurrent composition trains with,
``ISOEXEC_GDN_KERNEL=recurrent`` + ``ISOEXEC_GDN_FLA_BACKWARD=1``) on padded packed sequences.

A row with no cotangent at or after it in its sequence (TP / contiguous-CP host padding: the loss masks it) has an
exactly zero gradient in every token input. FLA's reverse scan of the gate gradient is ``sum(s) - cumsum(s) + s``
and leaves a rounding residue of ~1e-7 of the chunk's sum there; ``gdn_fla_backward.exact_zero_reverse_scan`` (bound
over the vendored backward's ``chunk_local_cumsum`` by the loader) returns exact zeros. Pinned here:

* padding rows: dq, dk, dv, dg, dbeta exactly zero (FLA's scan alone leaves dg dense nonzero);
* real rows: the bits of the unpadded pack (the wrapper changes no row that has a cotangent after it);
* the contiguous-CP hand-off form (``gdn_native_stateful.stateful_vjp``) the same way.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

DEV, BF = "cuda", torch.bfloat16
HV, K, V = 4, 128, 128
#: (real rows, trailing padding rows) per sequence
PADDED = {"one-chunk": [(61, 3)], "cp-shards": [(891, 5), (893, 3)], "long-tail": [(37, 27), (70, 122)]}
NAMES = ("q", "k", "v", "g", "beta")


def _pack(real_pad, seed=3):
    lanes = [n + p for n, p in real_pad]
    T = sum(lanes)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    r = lambda *s: torch.randn(*s, device=DEV, generator=gen)  # noqa: E731
    d = dict(q=torch.nn.functional.normalize(r(1, T, HV, K), dim=-1).to(BF),
             k=torch.nn.functional.normalize(r(1, T, HV, K), dim=-1).to(BF), v=r(1, T, HV, V).to(BF),
             g=torch.nn.functional.logsigmoid(r(1, T, HV) + 4.0).to(BF),
             beta=torch.rand(1, T, HV, device=DEV, generator=gen).to(BF), do=(r(1, T, HV, V) * 0.01).to(BF))
    cu, pad = [0], torch.zeros(T, dtype=torch.bool, device=DEV)
    for n, p in real_pad:
        pad[cu[-1] + n:cu[-1] + n + p] = True
        cu.append(cu[-1] + n + p)
    d["do"][:, pad] = 0
    return d, cu, pad


def _cu(bounds):
    return torch.tensor(bounds, dtype=torch.int64, device=DEV)


@pytest.mark.parametrize("pack", list(PADDED))
def test_chunk_vjp_gives_padding_rows_exactly_zero_gradients(pack):
    from isoexec.ops.gdn.shared.gdn_fla_backward import fla_chunk_vjp

    real_pad = PADDED[pack]
    d, cu, pad = _pack(real_pad)
    grads = fla_chunk_vjp(*(d[n] for n in NAMES), d["do"], None, _cu(cu), 64)
    for name, got in zip(NAMES, grads):
        tail = got[:, pad]
        assert not bool(tail.ne(0).any()), (
            f"d{name}: {int(tail.ne(0).sum())}/{tail.numel()} nonzero elements on padding rows, max "
            f"{float(tail.float().abs().max()):.3g} (real max {float(got[:, ~pad].float().abs().max()):.3g})")
    keep, real_cu = ~pad, [0]
    for n, _ in real_pad:
        real_cu.append(real_cu[-1] + n)
    plain = fla_chunk_vjp(*(d[n][:, keep].contiguous() for n in NAMES), d["do"][:, keep].contiguous(), None,
                          _cu(real_cu), 64)
    for name, got, want in zip(NAMES, grads, plain):
        assert torch.equal(got[:, keep].float(), want.float()) and got.dtype == want.dtype, f"d{name} real rows"


def test_native_stateful_vjp_gives_padding_rows_exactly_zero_gradients():
    """The native recurrent composition's contiguous-CP backward (raw q/k, a, b; in-kernel prep rebuilt eagerly)."""
    from isoexec.ops.gdn.shared.gdn_native_stateful import stateful_vjp

    real_pad = PADDED["cp-shards"]
    lanes = [n + p for n, p in real_pad]
    T = sum(lanes)
    gen = torch.Generator(device=DEV).manual_seed(5)
    r = lambda *s: torch.randn(*s, device=DEV, generator=gen)  # noqa: E731
    q, k, v = r(T, HV, K).to(BF), r(T, HV, K).to(BF), r(T, HV, V).to(BF)
    a, b = (r(T, HV) * 0.5).to(BF), (r(T, HV) * 0.5).to(BF)
    A_log, dt_bias = r(HV) * 0.3, r(HV) * 0.3
    do = (r(T, HV, V) * 0.01).to(BF)
    cu, pad = [0], torch.zeros(T, dtype=torch.bool, device=DEV)
    for n, p in real_pad:
        pad[cu[-1] + n:cu[-1] + n + p] = True
        cu.append(cu[-1] + n + p)
    do[pad] = 0
    grads = stateful_vjp(q, k, v, a, b, A_log, dt_bias, None, do, None, _cu(cu), len(lanes))
    for name, got in zip(("q", "k", "v", "a", "b"), grads):
        tail = got[pad]
        assert not bool(tail.ne(0).any()), (
            f"d{name}: {int(tail.ne(0).sum())}/{tail.numel()} nonzero elements on padding rows, max "
            f"{float(tail.float().abs().max()):.3g}")
