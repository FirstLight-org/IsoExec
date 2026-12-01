"""Measure the scheduled Q-A / KV-A projections, including separate and stock fused controls."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch

from bench_glm_flash_sparse import capture, device_occupancy
from isoexec.models.glm5_3_flash.attention import SparseAttentionWeights
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.models.glm5_3_flash.config import geometry


@torch.inference_mode()
def main():
    from isoexec.models.deepseek_v4_1_flash import providers
    from isoexec.models.glm5_3_flash.attention import _rms
    from isoexec.ops.norms.norms_sm100.ops import dual_rms_norm_round_scale
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--rows", nargs="+", type=int, default=[1, 37, 95, 128, 259, 641, 1536])
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--replays", type=int, default=16)
    args = ap.parse_args()
    g = geometry(json.loads((args.checkpoint / "config.json").read_text()))
    assert not g.checkpoint_fp8
    w = SparseAttentionWeights.from_checkpoint(args.checkpoint, g.sparse_layers[0])
    widths = [w.q_a_proj.shape[0], w.kv_a_proj_with_mqa.shape[0]]
    operand = torch.cat([w.q_a_proj.master, w.kv_a_proj_with_mqa.master])
    left, right = [replace(proj, master=part) for proj, part in
                   zip((w.q_a_proj, w.kv_a_proj_with_mqa), operand.split(widths), strict=True)]
    with_policy = Bf16CheckpointProjections(None, 8, 128)
    for target in (None, 37, 128, 271, 8192):
        provider = Bf16CheckpointProjections(None, 8, target)
        groups = [provider._split(operand.shape[1], provider.region(n)) for n in widths]
        pair = provider.bind_replicated_pair(left,right)
        assert (pair is not None) == (groups[0] > 1 and groups[0] == groups[1]), (target, groups)
    pair = with_policy.bind_replicated_pair(left, right)
    assert pair is not None and with_policy.bind_replicated_pair(w.q_a_proj, w.kv_a_proj_with_mqa) is None
    stock_linear = UnquantizedLinearMethod()
    stock_layer = SimpleNamespace(weight=operand)
    rng = torch.Generator(device="cuda").manual_seed(19193)
    inputs = [torch.randn((m,g.hidden), device="cuda", dtype=torch.bfloat16, generator=rng) for m in args.rows]
    assert providers._GEMM_LIB is None
    eps = g.rms_norm_eps
    def native_block(x):
        q, kv = stock_linear.apply(stock_layer, x).split(widths, dim=-1)
        return fused_q_kv_rmsnorm(q, kv, w.q_a_norm, w.kv_a_norm, eps)

    stock = [capture(lambda x=x: native_block(x)) for x in inputs]
    busy = device_occupancy()
    for x, stock_graph in zip(inputs, stock, strict=True):
        def separate():
            return (_rms(with_policy.linear(x, left), w.q_a_norm, eps),
                    _rms(with_policy.linear(x, right), w.kv_a_norm, eps))

        def joined():
            q, kv = pair(x)
            return dual_rms_norm_round_scale(q, kv, w.q_a_norm, w.kv_a_norm, eps)

        graphs = [capture(separate), capture(joined), stock_graph]
        for changed in (left.master, x, right.master, w.q_a_norm, w.kv_a_norm):
            changed.neg_()
            for graph, _ in graphs:
                graph.replay()
            torch.cuda.synchronize()
            expected = separate()
            for arm, (_, values) in enumerate(graphs):
                for y, want in zip(values,expected,strict=True):
                    if arm < 2:
                        assert torch.equal(y.contiguous().view(torch.int16), want.contiguous().view(torch.int16))
                    else:
                        assert (y.float()-want.float()).norm()/want.float().norm() < .015
        # The engine can replace a Parameter during a weight transaction. Each saved graph
        # must observe its replacement bytes at the same address, also on the following update.
        for member, companion, active in ((left, right, 0), (right, left, 1)):
            replacement = torch.nn.Parameter(-member.master)
            sources = (replacement,companion.master) if active == 0 else (companion.master,replacement)
            assert pair.refresh(*sources) == 1
            assert replacement.data_ptr() == member.master.data_ptr()
            for graph, _ in graphs:
                graph.replay()
            torch.cuda.synchronize()
            for actual, expected in zip(graphs[1][1], graphs[0][1], strict=True):
                assert torch.equal(actual.contiguous().view(torch.int16),expected.contiguous().view(torch.int16))
        samples = [[],[],[]]
        clean = []
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for turn in range(args.rounds):
            occupied = busy()
            for j in range(3):
                arm = (j+turn)%3
                start.record()
                for _ in range(args.replays):
                    graphs[arm][0].replay()
                end.record()
                end.synchronize()
                samples[arm].append(start.elapsed_time(end)*1000/args.replays)
            clean.append(not (occupied or busy()))
        medians = [statistics.median(v for v,ok in zip(seq,clean) if ok) for seq in samples] if any(clean) else None
        print(json.dumps(dict(m=x.shape[0], widths=widths, groups=with_policy._split(g.hidden,with_policy.region(widths[0])),
                              arm_order=["frozen_separate","paired","stock"],median_us=medians,clean=clean,rounds_us=samples,
                              words_per_update=x.shape[0]*sum(widths), weight_and_input_updates=5, replacement_parameters=2, boundary="qkv_a_and_norm",
                              native_gemm=stock_linear._gemm_impl.__name__,native_batch_invariant=envs.VLLM_BATCH_INVARIANT,
                              uuid=str(torch.cuda.get_device_properties(0).uuid))), flush=True)


if __name__ == "__main__":
    main()
