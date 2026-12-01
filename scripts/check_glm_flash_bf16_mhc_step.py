"""Isolate optimizer-main, trained-forward and sync representations in one first-step CPU probe."""
import argparse
import json
from pathlib import Path

import torch
from skyrl.backends.skyrl_train.weight_sync.sources import wire_dtype
from isoexec.models.glm5_3_flash import config, layers
from isoexec.ops.residual.mhc_sm100 import reference


def compare(a, b):
    af, bf = a.float(), b.float()
    return dict(elements=a.numel(), unequal=int((af != bf).sum()), max_abs=float((af-bf).abs().max()),
                relative_l2=float((af-bf).norm() / bf.norm().clamp_min(1e-30)))


def run(path, rows):
    g = config.geometry(json.loads((path / "config.json").read_text()))
    ck = layers.Checkpoint(path, device="cpu")
    w = layers.MhcWeights.from_checkpoint(ck, "model.language_model.layers.0.hc_attn")
    ck.close()
    gen = torch.Generator().manual_seed(20261201)
    x = torch.randn((rows, 4, g.hidden), generator=gen).bfloat16()
    f = w.fn.double().requires_grad_()
    _, post, mix, collapsed, *_ = reference.split_reference(
        x, f, w.scale, w.base, rms_eps=g.rms_norm_eps, hc_eps=g.hc_eps, iters=g.hc_sinkhorn_iters)
    ys = (post, mix, collapsed)
    dy = [torch.randn(y.shape, generator=gen).to(y.dtype) for y in ys]
    grad, = torch.autograd.grad(ys, f, dy)
    # Apply the same unit L2 input gradient to isolate the parameter and wire
    # precision from DP reductions, other layers, or any particular training batch.
    grad = (grad / grad.norm()).float()

    def step(dgrad):
        main = torch.nn.Parameter(w.fn.float())
        opt = torch.optim.AdamW([main], lr=1e-6, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                                foreach=False, fused=False)
        main.grad = dgrad.float()
        opt.step()
        return main.detach()

    native_main, iso_main = step(grad), step(grad.bfloat16())
    native_fn, iso_fn = native_main, iso_main.bfloat16()
    nw, iw = native_fn.to(wire_dtype(native_fn, torch.bfloat16)), iso_fn
    assert nw.dtype == torch.float32 and iw.dtype == torch.bfloat16
    k = x.flatten(1).double()

    def proj(fn):
        return k @ fn.double().T

    return dict(layer=0, operand="hc_attn_fn", rows=rows, dtype_on_disk=str(w.fn.dtype),
                lr=1e-6, betas=[0.9, 0.999], eps=1e-8, weight_decay=0.01,
                main={"native":str(native_main.dtype), "isoexec":str(iso_main.dtype)},
                wire={"native":str(nw.dtype), "isoexec":str(iw.dtype)},
                input_gradient_bf16_vs_fp32=compare(grad.bfloat16(),grad),
                main_difference=compare(iso_main,native_main), public_difference=compare(iw,nw),
                native_update=compare(nw,w.fn), isoexec_visible_update=compare(iw,w.fn),
                native_wire_rounded_bf16_vs_isoexec_wire=compare(nw.bfloat16(),iw),
                projections_after_update=compare(proj(iw),proj(nw)),
                initial_forward_projection=compare(proj(w.fn),proj(w.fn.float())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--rows", type=int, default=7)
    a = ap.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(a.checkpoint, a.rows), indent=2))
