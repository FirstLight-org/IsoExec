"""Audit the released KDA depthwise taps and isolate one optimizer/engine weight refresh on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from isoexec.models.glm5_3_flash.weight import SqueezeTaps
from skyrl.backends.skyrl_train.weight_sync.sources import wire_dtype


def conv(x, taps):
    history = torch.nn.functional.pad(x, (0, 0, taps.shape[1] - 1, 0)).unfold(0, taps.shape[1], 1)
    return torch.nn.functional.silu((history * taps).sum(dim=-1))


def compare(a, b):
    diff = a.double() - b.double()
    return dict(elements=a.numel(), unequal=int((diff != 0).sum()), max_abs=diff.abs().max().item(),
                relative_l2=(diff.norm()/b.double().norm().clamp_min(1e-30)).item())


def transformers_load(checkpoint):
    """Run the real HF BF16 loader using original layer-zero operands and H4096."""
    from safetensors.torch import save_file
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

    raw = json.loads((checkpoint / "config.json").read_text())["text_config"]
    # Only unrelated embedding/FFN widths and the layer count are reduced. The
    # real KDA projection/head geometry, taps and mHC dimensions are retained.
    raw.update(vocab_size=512, intermediate_size=512, num_hidden_layers=1, first_k_dense_replace=1,
               pad_token_id=0, bos_token_id=1, eos_token_id=2)
    for field in ("layer_types", "mlp_layer_types", "indexer_types"):
        raw[field] = raw[field][:1]
    cfg = Glm5NextTextConfig(**raw)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    taps = [f"layers.0.self_attn.{v}_conv1d.weight" for v in ("q", "k", "v")]
    roles = ("fn", "base", "scale")
    source = {}
    for name in [*taps, *(f"layers.0.hc_attn_{r}" for r in roles)]:
        released_name = f"model.language_model.{name}"
        with safe_open(checkpoint / index[released_name], framework="pt") as f:
            source[name] = f.get_tensor(released_name)

    with TemporaryDirectory() as temp:
        cfg.save_pretrained(temp)
        save_file(source, str(Path(temp) / "model.safetensors"), metadata={"format": "pt"})
        model = Glm5NextTextModel.from_pretrained(temp, dtype=torch.bfloat16, local_files_only=True)
    conv = model.layers[0].self_attn.conv1d.weight
    expected = torch.cat([source[k] for k in taps])
    assert conv.dtype == torch.float32 and conv.requires_grad and torch.equal(conv, expected.float())
    result = {"kda_taps": dict(shape=list(conv.shape), source_dtype=str(expected.dtype),
                               registered_dtype=str(conv.dtype), trainable=conv.requires_grad,
                               differing_from_source=compare(conv.detach(), expected)["unequal"])}
    for name in roles:
        original = source[f"layers.0.hc_attn_{name}"]
        registered = getattr(model.layers[0].attn_hc, name)
        result[name] = dict(shape=list(registered.shape), source_dtype=str(original.dtype),
                            registered_dtype=str(registered.dtype), trainable=registered.requires_grad,
                            differing_from_source=compare(registered.detach(), original)["unequal"])
    return result


def first_step(checkpoint, rows):
    weights = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    keys = sorted(name for name in weights if name.startswith("model.language_model.layers.")
                  and name.rsplit(".", 2)[-2] in ("q_conv1d", "k_conv1d", "v_conv1d"))
    digest, checked_bytes, layer0 = hashlib.sha256(), 0, {}
    for name in keys:
        with safe_open(checkpoint / weights[name], framework="pt", device="cpu") as shard:
            original = shard.get_tensor(name)
        if original.dtype != torch.bfloat16:
            raise ValueError(f"{name} stored as {original.dtype}")
        transformed = SqueezeTaps().convert({name:[original]}, [name], [name])[name]
        assert torch.equal(transformed, original.squeeze(1).float())
        digest.update(name.encode()+b"\0"+original.contiguous().view(torch.uint8).numpy().tobytes())
        checked_bytes += original.numel() * original.element_size()
        if ".layers.0." in name:
            layer0[name.rsplit(".",2)[-2]] = original.squeeze(1)
    if len(keys) != 102 or set(layer0) != {"q_conv1d","k_conv1d","v_conv1d"}:
        raise ValueError("expected all 102 KDA tap tensors of the official text model")
    released = torch.cat([layer0[k] for k in ("q_conv1d", "k_conv1d", "v_conv1d")])
    gen = torch.Generator().manual_seed(20261201)
    x = torch.randn(rows, released.shape[0], generator=gen).bfloat16().double()
    dw = torch.randn(x.shape, generator=gen).bfloat16().double()
    ref = released.double().requires_grad_()
    grad, = torch.autograd.grad(conv(x, ref), (ref,), dw)
    grad = (grad / grad.norm()).float()

    def update(g):
        main = torch.nn.Parameter(released.float())
        opt = torch.optim.AdamW([main], lr=1e-6, betas=(.9,.999), eps=1e-8, weight_decay=.01,
                                foreach=False, fused=False)
        main.grad = g.float()
        opt.step()
        return main.detach()

    native_main, iso_main = update(grad.bfloat16()), update(grad)
    native_param, iso_param = native_main.bfloat16(), iso_main
    native_wire = native_param.to(wire_dtype(native_param, torch.bfloat16))
    assert native_wire.dtype == torch.bfloat16
    native_engine, iso_engine = native_wire.float(), iso_param
    return dict(tensors=len(keys), validated_source_bytes=checked_bytes, source_name_value_sha256=digest.hexdigest(),
                layer=0, taps=["q","k","v"], packed_rows=rows,
                common_ref="causal cross-correlation + SiLU; FP64 forward/backward; common unit-L2 gradient",
                native_registered_update=compare(native_param,released), iso_registered_update=compare(iso_param,released),
                optimizer_main=compare(iso_main,native_main), engine_taps=compare(iso_engine,native_engine),
                iso_if_rounded_to_native_wire=compare(iso_param.bfloat16(),native_wire),
                fp64_engine_output=compare(conv(x,iso_engine.double()),conv(x,native_engine.double())),
                bf16_engine_output=compare(conv(x,iso_engine.double()).bfloat16(),conv(x,native_engine.double()).bfloat16()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--rows", type=int, default=7)
    ap.add_argument("--hf-load", action="store_true", help="also exercise Transformers' real BF16 loader")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = first_step(args.checkpoint, args.rows)
    if args.hf_load:
        result["transformers_bf16_layer0"] = transformers_load(args.checkpoint)
    serialized = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n")
    else:
        print(serialized)
