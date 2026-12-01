"""Matched single-process controls for the released-weight BF16 MoE implementation."""
import hashlib
import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import torch
from flashinfer import autotune
from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import set_forward_context

from isoexec.models.glm5_3_flash import graphs, parallel, seams
from isoexec.ops.moe.moe_sm100 import ops


def file_module(name, source):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fingerprint(repo, binary):
    return dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
                repo=str(repo.resolve()), binary=str(binary.resolve()),
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())


def load_revision(repo, binary, name):
    """Load a second archived Python implementation and its original pybind extension side-by-side."""
    model = repo / 'isoexec/models/glm5_3_flash'
    linear = repo / 'isoexec/ops/moe/moe_sm100'
    alias = 'isoexec.models.glm5_3_flash._ablation_' + name
    namespace = ModuleType(alias)
    namespace.__path__ = [str(model)]
    sys.modules[alias] = namespace
    for part in (graphs, parallel, seams):
        sys.modules[alias + '.' + part.__name__.split('.')[-1]] = part
    ext = file_module(alias + '.isoexec_moe_sm100_cuda', binary)
    provider = 'isoexec.ops.moe.moe_sm100._ablation_' + name
    r = file_module(provider + '_ops', linear / 'ops.py')
    gemm = file_module(provider + '_linear', linear / 'grouped_linear.py')
    # Both source revisions import the same canonical extension name. Keep each private binding
    # attached to the pybind binary that was built from its own source tree.
    r.extension = gemm.extension = lambda: ext
    grouped = file_module(alias + '.grouped_bf16', model / 'grouped_bf16.py')
    grouped.ops, grouped.ExpertLinear = r, gemm.ExpertLinear
    bf16 = file_module(alias + '.bf16', model / 'bf16.py')
    return bf16.Bf16CheckpointProjections, fingerprint(repo, binary)


def run(args, cfg, weights, native, iso, info, bindings, measure):
    if info['native_ep'] != 1 or info['backend'] != 'TrtLlmBf16ExpertsMonolithic':
        raise RuntimeError('ablation requires one rank and the actual stock BF16 TRT-LLM kernel')
    if not args.native_tuning_cache:
        raise ValueError('ablation requires a recorded native tactic for each shape')
    token_counts = [*args.decode, *args.prefill]
    if len(token_counts) != 1:
        raise ValueError('use one input size per native tactic receipt')
    rows = token_counts[0]
    phase = 'decode' if args.decode else 'prefill'
    native_tactics = Path(args.native_tuning_cache)
    a, a_info = load_revision(args.ffn_ablation[0], args.ffn_ablation[1], 'legacy')
    b, b_info = load_revision(args.ffn_ablation[2], args.ffn_ablation[3], 'separate')
    c_info = fingerprint(Path(__file__).resolve().parents[1], Path(ops.extension().__file__))
    for receipt in (a_info, b_info, c_info):
        if len(receipt['binary_sha256']) != 64:
            raise AssertionError('missing compiled implementation identity')
    providers = dict(legacy_cut=(a,0,True), legacy_full=(a,0,False), row_fused_tile0=(b,0,False),
                     row_fused_tile32=(b,32,False), fc1_fused_tile32=(type(iso),32,False))
    gen = torch.Generator(device=weights.router.device).manual_seed(790 + rows)
    def sample():
        return torch.randn(rows, weights.router.shape[1], device=weights.router.device, dtype=torch.bfloat16,
                           generator=gen)
    x = sample()
    native_mode = 'vllm'
    checks, records, graphs_and_outputs, eager = [], {}, {}, {}
    ref = type(iso)(None, 8, 128)
    ref.grouped = False
    with set_forward_context(None, cfg, num_tokens=rows):
        bindings.native()
        with autotune(cache=str(native_tactics), tuning_buckets=(rows,), round_up=True):
            native(x)
        tactic_bytes = native_tactics.read_bytes()
        tactic = json.loads(tactic_bytes)
        if not any('trtllm_bf16_moe' in k for k in tactic):
            raise RuntimeError('native tactic cache contains no actual TRT-LLM BF16 record')
        native_graph = torch.cuda.CUDAGraph()
        with graph_capture(x.device) as context:
            with torch.cuda.graph(native_graph, stream=context.stream):
                yn = native(x)
        graphs_and_outputs[native_mode] = (native_graph, yn)
        eager[native_mode] = lambda: native(x)
        bindings.isoexec()
        for name, (ctor, tile, host_cut) in providers.items():
            model = ctor(None, 8, 128)
            model.grouped = True
            bank = replace(weights, cache={})
            def call(m=model, w=bank):
                return m.moe(x, w, decode=phase=='decode')
            with patch.dict(os.environ, ISOEXEC_GROUPED_BF16_TOKEN_TILE=str(tile)):
                call()
                if host_cut:
                    with graphs.capture() as chain:
                        y = call()
                else:
                    with graphs.capture() as chain:
                        y = model._moe(x, bank)
            if bool(chain.breaks) != host_cut:
                raise RuntimeError(f'unexpected capture topology for {name}: {chain.breaks} breaks')
            records[name] = dict(tile=tile, breaks=chain.breaks, segments=chain.segments,
                                 implementation='A' if ctor is a else 'B' if ctor is b else 'C')
            graphs_and_outputs[name], eager[name] = (chain, y), call
        for _ in range(2):
            x.copy_(sample())
            bindings.isoexec()
            y_ref = ref._moe(x, replace(weights,cache={}))
            if not torch.isfinite(y_ref).all().item():
                raise RuntimeError('the declared schedule produced a nonfinite reference')
            bindings.native()
            y_native = native(x)
            if not torch.isfinite(y_native).all().item():
                raise RuntimeError('nonfinite native control')
            agreement = {}
            for name, (g, y) in graphs_and_outputs.items():
                (bindings.native if name == native_mode else bindings.isoexec)()
                g.replay()
                expect = y_native if name == native_mode else y_ref
                graph_disagreement = (y.view(torch.int16) != expect.view(torch.int16)).sum().item()
                eager_disagreement = (eager[name]().view(torch.int16) != expect.view(torch.int16)).sum().item()
                agreement[name] = [graph_disagreement, eager_disagreement]
                if graph_disagreement or eager_disagreement:
                    raise AssertionError(f'{name} failed its bitwise control: {agreement[name]}')
            checks.append(agreement)
        measurements = {}
        # legacy_cut and legacy_full differ only in replay topology, so their eager entry is identical.
        for mode, funcs in [('graph',{k:g.replay for k,(g,o) in graphs_and_outputs.items()}),
                            ('eager',{k:f for k,f in eager.items() if k!='legacy_full'})]:
            median, samples, clean = measure(funcs,args.rounds,args.replays,{},bindings=bindings)
            ratios = {k:median[k]/median[native_mode] for k in median if median[k] and median[native_mode]}
            measurements[mode] = dict(median_us=median, round_us=samples, clean_rounds=clean,
                                      ratio_to_native=ratios)
        print(json.dumps(dict(kind='bf16_layer_ablation', phase=phase, tokens=rows, checks=checks, modes=records,
            implementations=dict(A=a_info,B=b_info,C=c_info), native_tactic=tactic,
            native_tactic_sha256=hashlib.sha256(tactic_bytes).hexdigest(), native_dispatch=bindings.receipt(),
            rounds=args.rounds,replays=args.replays,measurements=measurements,**info)), flush=True)
