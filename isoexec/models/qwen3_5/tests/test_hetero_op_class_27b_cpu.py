"""What ``ISOEXEC_OP_CLASS`` binds, and still refuses, for the 27B dense Qwen3.x op set: a model with the 27B
widths (hidden 5120, 24 / 4 heads x 256, GDN 16 x 128 / 48 x 128, intermediate 17408, vocabulary 248320; one
attention layer per three GDN layers) is placed on the CPU with the device arch pinned.

The class GEMM provider's install needs the device; it is stubbed (its resolution is ``test_op_class_cpu.py``'s).
Everything else is the production resolution path. No kernel is built or run."""

from __future__ import annotations

import copy

import pytest

from isoexec.core import op_class_env as env
from isoexec.ops import _dispatch, _op_class, _resolve

SIDE = {"sm90": "sm90_100", "sm100": "sm100_90"}

#: What the class does not implement for this model: nothing since the GDN core and its short convolution joined
#: it. The test fails when this list is wrong in either direction.
STILL_REFUSED = set()

#: op id -> (impl, provider suffix) the class binds; ``{side}`` is the device's side.
CLASS_BOUND = {
    "mm": ("hetero_gemm_segtree_v1", "ops.mm.mm_{side}"),
    "attention.core.gqa": ("hetero_attn_segtree_v2_varlen", "ops.attention.gqa_{side}"),
    "attention.gate": ("hetero_sigmoid_gate_v1", "ops.attention.gate_{side}"),
    "norms.qk": ("hetero_qk_norm_rope_v1", "ops.attention.rope_{side}"),
    "norms.rms.pre_attn": ("hetero_rms_v1", "ops.norms.norms_{side}"),
    "norms.rms.pre_mlp": ("hetero_rms_v1", "ops.norms.norms_{side}"),
    "norms.rms.final": ("hetero_rms_v1", "ops.norms.norms_{side}"),
    "norms.gated_out": ("hetero_gated_v1", "ops.norms.norms_{side}"),
    "mlp.act": ("hetero_silu_mul_v1", "ops.mlp.mlp_{side}"),
    "logprobs.log_softmax": ("hetero_online_leaf8_v1", "ops.logprobs.logprobs_{side}"),
    # arch-neutral eager bindings registered in the class with a statement
    "logprobs.head": ("eager", "ops.logprobs"),
    "logprobs.lm_head_slice": ("identity", "ops.logprobs"),
    "embed.lookup": ("eager", "ops.embed"),
    # the GatedDeltaNet layer: one recipe id for both sides (ops/gdn/hetero_recipe.py, hetero_recipe_conv.py)
    "gdn.core": ("hetero_gdn_cpr_v1", "ops.gdn.gdn_{side}"),
    "conv.short": ("hetero_conv_v1", "ops.gdn.conv_{side}"),
}


def _raw_27b():
    from isoexec.models.qwen3_5.tests.tiny import TINY_DENSE_HF

    raw = copy.deepcopy(TINY_DENSE_HF)
    raw["text_config"].update(hidden_size=5120, num_attention_heads=24, num_key_value_heads=4, head_dim=256,
                              linear_num_key_heads=16, linear_num_value_heads=48, linear_key_head_dim=128,
                              linear_value_head_dim=128, intermediate_size=17408, vocab_size=248320)
    raw["text_config"]["rope_parameters"]["mrope_section"] = [11, 11, 10]
    return raw


@pytest.fixture
def place_27b(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from isoexec.ops.mm import hetero_recipe as mm_recipe, trainer
    from isoexec.ops.mm.hetero_gemm import provider

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    def run(arch: str, side: str, *, incomplete: bool):
        from isoexec.compiler.source import ModelSource
        from isoexec.nn import resolved_ops
        from isoexec.nn.inspect import place
        from isoexec.runtimes.parallel import trivial_placement

        monkeypatch.setattr(_dispatch, "ARCH", arch)
        monkeypatch.setenv(env.CLASS_ENV, "hetero")
        monkeypatch.setenv(env.INCOMPLETE_ENV, "1") if incomplete else monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
        monkeypatch.delenv("ISOEXEC_GDN_KERNEL", raising=False)
        monkeypatch.setattr(provider, "install", lambda op_class: True)
        monkeypatch.setattr(trainer, "pin_recorded_impl", lambda: mm_recipe.IMPL_ID)
        clear()
        model = ModelSource("isoexec.models.qwen3_5").build_meta(_raw_27b())
        place(model, trivial_placement(side=side))
        bound = {}
        for slots in resolved_ops(model).values():
            for b in slots.values():
                bound.setdefault(b.op, set()).add((b.impl, b.provider))
        return bound

    yield run
    clear()


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_the_trainer_op_set_of_the_27b_model_under_the_class(place_27b, arch, capsys):
    bound = place_27b(arch, "trainer", incomplete=True)
    capsys.readouterr()
    # every op this change covers is the class's, with the same impl id on both devices
    for op, (impl, provider) in CLASS_BOUND.items():
        assert bound[op] == {(impl, provider.format(side=SIDE[arch]))}, op
    # what fell back to the arch family is exactly what the class still refuses for this model
    assert set(_op_class.fell_back()) == STILL_REFUSED
    uncovered = {op for op in bound if not op.startswith("collectives.") and op not in CLASS_BOUND}
    assert uncovered == set()


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_the_engine_op_set_of_the_27b_model_under_the_class(place_27b, arch):
    """The engine's placement walk binds the stateless ops (its stateful cores -- attention, GDN, conv -- are
    attached by the runtime afterwards): none of them falls back."""
    bound = place_27b(arch, "engine", incomplete=True)
    assert _op_class.fell_back() == {}
    for op in ("mm", "attention.gate", "norms.qk", "norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final",
               "norms.gated_out", "mlp.act", "embed.lookup", "logprobs.head"):
        impl, provider = CLASS_BOUND[op]
        assert bound[op] == {(impl, provider.format(side=SIDE[arch]))}, op


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_without_the_development_switch_the_27b_op_set_resolves_completely(place_27b, arch):
    """No op of the 27B trainer walk is refused by the class and none falls back to an arch family: every bound
    op (collectives aside) is the class's, with the impl id both devices bind."""
    bound = place_27b(arch, "trainer", incomplete=False)
    assert _op_class.fell_back() == {}
    ops = {op for op in bound if not op.startswith("collectives.")}
    assert ops == set(CLASS_BOUND)
    for op in ops:
        impl, provider = CLASS_BOUND[op]
        assert bound[op] == {(impl, provider.format(side=SIDE[arch]))}, op


def test_both_sides_bind_the_same_impls_and_report_the_same_record(place_27b):
    hopper = place_27b("sm90", "trainer", incomplete=True)
    rec_h = _op_class.record()
    blackwell = place_27b("sm100", "trainer", incomplete=True)
    rec_b = _op_class.record()
    covered = set(CLASS_BOUND)
    assert {op: {i for i, _ in hopper[op]} for op in covered} == {op: {i for i, _ in blackwell[op]} for op in covered}
    assert rec_h["recipes"] == rec_b["recipes"]
    for key in ("gdn", "conv.short"):
        assert len(rec_h["recipes"][key]["digest"]) == 24, key
    for key in ("norms.rms", "norms.gated_out", "norms.qk", "rope.apply", "mlp.act", "attention.gate", "logprobs",
                "residual.add", "embed.lookup", "mm", "attention.core.gqa"):
        assert len(rec_h["recipes"][key]["digest"]) == 24, key
