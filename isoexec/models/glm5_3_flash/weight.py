"""Map the official GLM-5.3-Flash BF16 or FP8 checkpoint to the component parameters in ``runtime.py``.
The BF16 release loads projection weights directly by name.

    model.language_model.embed_tokens.weight           -> embed.weight
    model.language_model.layers.{i}.self_attn.*        -> layers.{i}.kda.*  (linear_attention)  |  layers.{i}.sparse.*
    model.language_model.layers.{i}.*                  -> layers.{i}.*      (hc_*, the two norms, mlp.*)
    model.language_model.norm.weight                   -> norm.weight
    lm_head.weight                                     -> head.weight

FP8 projections (E4M3 codes ``.weight`` and FP32 multipliers per 128 x 128 block ``.weight_scale_inv``: the sparse
layers' q_a / q_b / kv_a / o projections and every MLP / expert projection) are one converter each, two sources to
three registered tensors (``fp8_targets``): the BF16 master ``.weight`` (``seams.ProjWeight.from_checkpoint``, the
decode the in-process model uses) and the forward's operand of the released weight, ``.codes`` / ``.exponents``
(``ue8m0.requantize`` of the checkpoint's own codes and multipliers: load-time checkpoint codes).
The sparse and KDA attention holders have different names because ``o_proj`` is FP8 in one and BF16 in the other. KDA
convolution taps ``[C, 1, 4]`` BF16 load as FP32 ``[C, 4]`` (widened exactly).

Not built (ignored): the vision tower (``model.visual.*``) and the MTP row (``layers.{L}.*`` of the released
checkpoint, the row after the last decoder layer).
"""
from __future__ import annotations

import torch
from transformers.core_model_loading import ConversionOps, WeightConverter, WeightRenaming

from .config import LAYER_KDA
from .runtime import MLP_PROJ, SPARSE_FP8, geometry_of

_NOT_BUILT = (r"^model\.visual\.", r"^model\.mtp\.", r"^mtp\.")
_TEXT = "model.language_model."


OPERAND_SUFFIXES = ("codes", "exponents")
#: What ``DecodeFp8`` returns under the master's name on a side that registers no master (never written anywhere).
NO_MASTER = torch.empty(0, dtype=torch.bfloat16)


def fp8_targets(weight, scale, master: bool = True) -> tuple:
    """A checkpoint FP8 tensor -> what the model registers for it: ``(master, codes, exponents)``.

    * ``master``: BF16, the checkpoint's code x block multiplier rounded to BF16 (``seams.ProjWeight.from_checkpoint``);
      the tensor the trainer updates.
    * ``codes`` (E4M3 bytes ``[N, K]``) and ``exponents`` (UE8M0 bytes ``[N / 128, K / 128]``): the forward's
      operand of the RELEASED weight, ``mm.glm_fp8_sm100.ue8m0.requantize(codes, scale)`` of the checkpoint's own
      codes and multipliers -- what both sides run until the tensor's master is updated. Returned as the model
      registers them: raw bytes typed BF16, ``[N, K / 2]`` and ``[N / 128, K / 256]`` (``runtime.Proj``).

    ``master`` False (an engine, which registers no master): the first entry is None and the decode is skipped.
    Computed on the GPU when one is visible (the arithmetic of the in-process oracle's load)."""
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0

    from .seams import ProjWeight

    if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32:
        raise TypeError(f"expected E4M3 codes and FP32 block multipliers, got {weight.dtype} / {scale.dtype}")
    home = weight.device
    if torch.cuda.is_available():
        weight, scale = weight.cuda(), scale.cuda()
    decoded = ProjWeight.from_checkpoint(weight, scale).master.to(home) if master else None
    operand = ue8m0.requantize(weight, scale)
    return (decoded, operand.codes.contiguous().view(torch.bfloat16).to(home),
            operand.exponents.contiguous().view(torch.bfloat16).to(home))


class DecodeFp8(ConversionOps):
    """``{E4M3 codes, FP32 block multipliers}`` -> the BF16 master and the released operand (``fp8_targets``):
    targets ``.weight``, ``.codes``, ``.exponents``."""

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, full_layer_name=None, model=None, **kwargs):
        weight, scale = (input_dict[pattern][0] for pattern in source_patterns)
        stem = full_layer_name.removesuffix(".weight")
        try:
            held = model.get_parameter(full_layer_name)
        except AttributeError:
            held = None                # an engine: no master of an FP8 tensor is registered
        try:
            master, codes, exponents = fp8_targets(weight, scale, master=held is not None)
        except TypeError as exc:
            raise TypeError(f"{full_layer_name}: {exc}") from None
        if held is not None:
            if tuple(master.shape) != tuple(held.shape):
                raise ValueError(f"{full_layer_name}: checkpoint shape {tuple(master.shape)} != {tuple(held.shape)}")
        else:
            want = tuple(model.get_parameter(f"{stem}.codes").shape)     # raw bytes typed BF16: [N, K / 2]
            if tuple(codes.shape) != want:
                raise ValueError(f"{full_layer_name}: checkpoint shape {tuple(weight.shape)} != [{want[0]}, {2 * want[1]}]")
        if master is None:
            # the loader skips the name (it is not registered on this side: a remote name, like an expert of
            # another EP rank); the entry only keeps "one converted tensor per target" true
            master = NO_MASTER
        return dict(zip(target_patterns, (master, codes, exponents)))


class Fp8Converter(WeightConverter):
    """Two sources (codes, multipliers) -> three registered tensors (master, operand codes, operand exponents):
    many to many, which HF's ``WeightConverter`` admits for its internal operations only. The loader
    (``compiler/realization/weights.py``) admits a converter that declares ``many_to_many``."""

    many_to_many = True

    def __init__(self, source_patterns, target_patterns, operations):
        from transformers.core_model_loading import WeightTransform

        WeightTransform.__init__(self, source_patterns, target_patterns)
        self.operations = operations
        self.force_cpu = False


class SqueezeTaps(ConversionOps):
    """Convolution taps ``[C, 1, K]`` -> FP32 ``[C, K]`` (every BF16 value is exact in FP32)."""

    @torch.no_grad()
    def convert(self, input_dict, source_patterns, target_patterns, full_layer_name=None, model=None, **kwargs):
        (value,) = (item for values in input_dict.values() for item in values)
        if value.dim() != 3 or value.shape[1] != 1:
            raise ValueError(f"{full_layer_name}: expected taps [C, 1, K], got {tuple(value.shape)}")
        return {target_patterns[0]: value.float().squeeze(1).contiguous()}


def _decode(stem: str) -> WeightConverter:
    escaped = stem.replace(".", r"\.")
    return Fp8Converter(source_patterns=[rf"\.{escaped}\.weight$", rf"\.{escaped}\.weight_scale_inv$"],
                        target_patterns=[f".{stem}.weight", *(f".{stem}.{n}" for n in OPERAND_SUFFIXES)],
                        operations=[DecodeFp8()])


def stack_name(name: str, geom) -> str:
    """Checkpoint key of the text tower -> module path (the renamings below, as a function). A reduced-depth
    checkpoint's layer ids are mapped to rows (``GlmGeometry.checkpoint_layer``); a layer no row is taken from
    lands under ``unbuilt.layers.``."""
    if name == "lm_head.weight":
        return "head.weight"
    if not name.startswith(_TEXT):
        return name
    rest = name[len(_TEXT):]
    if rest.startswith("embed_tokens."):
        return "embed." + rest[len("embed_tokens."):]
    if rest.startswith("layers."):
        _, i, tail = rest.split(".", 2)
        rows = {geom.checkpoint_layer(row): row for row in range(len(geom.layers))}
        if int(i) not in rows:
            return f"unbuilt.layers.{i}.{tail}"
        row = rows[int(i)]
        if tail.startswith("self_attn."):
            holder = "kda" if geom.layers[row] == LAYER_KDA else "sparse"
            tail = f"{holder}." + tail[len("self_attn."):]
        return f"layers.{row}.{tail}"
    return rest


def checkpoint_conversion_mapping(config) -> list[WeightConverter | WeightRenaming]:
    geom = geometry_of(config)
    text = _TEXT.replace(".", r"\.")
    mapping: list[WeightConverter | WeightRenaming] = [
        WeightRenaming(rf"^{text}embed_tokens\.", "embed."),
        WeightRenaming(rf"^{text}norm\.", "norm."),
        WeightRenaming(r"^lm_head\.", "head."),
    ]
    # every row: the checkpoint's layer id (the released id of a reduced-depth checkpoint) -> the row. Each
    # pattern is anchored on the checkpoint's prefix, so a renamed key is never renamed again.
    for row, kind in enumerate(geom.layers):
        holder = "kda" if kind == LAYER_KDA else "sparse"
        stored = geom.checkpoint_layer(row)
        mapping.append(WeightRenaming(rf"^{text}layers\.{stored}\.self_attn\.", f"layers.{row}.{holder}."))
        mapping.append(WeightRenaming(rf"^{text}layers\.{stored}\.", f"layers.{row}."))
    mapping.append(WeightRenaming(rf"^{text}layers\.", "unbuilt.layers."))        # the MTP row, layers not taken
    if geom.checkpoint_fp8:
        mapping += [_decode(f"sparse.{name}") for name in SPARSE_FP8]
        mapping += [_decode(name) for name in MLP_PROJ]
    mapping += [WeightConverter(source_patterns=rf"\.{n}_conv1d\.weight$", target_patterns=f".{n}_conv1d.weight",
                                operations=[SqueezeTaps()]) for n in "qkv"]
    return mapping


def ignored_checkpoint_patterns(config) -> tuple[str, ...]:
    """Checkpoint keys no component receives: the vision tower and layers no row is taken from (the MTP row after
    the last decoder layer)."""
    return _NOT_BUILT + (r"^unbuilt\.layers\.",)


__all__ = ["DecodeFp8", "Fp8Converter", "NO_MASTER", "OPERAND_SUFFIXES", "SqueezeTaps", "fp8_targets", "checkpoint_conversion_mapping", "ignored_checkpoint_patterns", "stack_name"]
