"""The per-shape benchmark releases graph owners outside the next capture."""
from collections import Counter
from contextlib import contextmanager, nullcontext
import gc
import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("pynvml")
pytest.importorskip("flashinfer")
pytest.importorskip("vllm.models.glm5next.common.model")
from scripts import bench_glm_flash_ep_layer as bench


def test_two_prefill_captures_release_previous_graphs_outside_capture(monkeypatch):
    recording = []
    destroyed = []

    class Graph:
        segments = ()

        def replay(self):
            pass

        def __del__(self):
            destroyed.append(bool(recording))

    @contextmanager
    def record(graph, **kw):
        recording.append(True)
        try:
            yield graph
        finally:
            recording.pop()

    monkeypatch.setenv("ISOEXEC_GLM53_EP_OVERLAP", "replicated_decode")
    group = SimpleNamespace(device_group=None)
    monkeypatch.setattr(bench, "get_tp_group", lambda: group)
    monkeypatch.setattr(bench, "get_ep_group", lambda: group)
    monkeypatch.setattr(bench.parallel, "DistTp", lambda _: SimpleNamespace(size=1, rank=0))
    monkeypatch.setattr(bench, "DistComm", lambda _: SimpleNamespace(group=None))
    monkeypatch.setattr(bench.parallel.EpGroup, "of", lambda _, comm: SimpleNamespace(size=1, comm=comm))
    monkeypatch.setattr(bench.dist, "all_gather_object", lambda out, obj, group: out.__setitem__(0, obj))
    monkeypatch.setattr(bench.dist, "all_reduce", lambda *args, **kw: None)
    monkeypatch.setattr(bench.torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="host-test"))
    monkeypatch.setattr(bench.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(bench.torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(bench.torch.cuda, "graph", record)
    monkeypatch.setattr(bench.graphs, "capture", lambda: record(Graph()))
    contexts = []
    @contextmanager
    def tune(**kw):
        contexts.append(kw)
        try:
            yield
        finally:
            contexts.pop()

    def native(x):
        assert contexts[0] == dict(tune_mode=False, tuning_buckets=(x.shape[0],), round_up=True)
        return x

    monkeypatch.setattr(bench, "autotune", tune)
    monkeypatch.setattr(bench, "set_forward_context", lambda *args, **kw: nullcontext())
    monkeypatch.setattr(bench, "graph_capture", lambda _: nullcontext(SimpleNamespace(stream=None)))
    monkeypatch.setattr(bench, "measure", lambda funcs, *_, **kwargs: ({}, {k: [1.] for k in funcs}, [True]))
    weights = SimpleNamespace(router=torch.zeros((1, 4)), top_k=8)
    monkeypatch.setattr(bench, "load_layer", lambda *args: (native, SimpleNamespace(moe=lambda x, *a, **kw: x),
                                                           weights, {}))
    cfg = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(n_routed_experts=1)))
    args = SimpleNamespace(checkpoint=None, deployment=None, seed=811, inference_mode=False, layer=3, decode=[1, 2], prefill=[46, 58, 91], rounds=1,
                           replays=1, capture_prefill=True, control_overlap="serial", profile=False,
                           observed={}, graph_observed={}, rl_capture_sizes=[], post_down_mega=False,
                           activation_corpus=None, compare_direct_slots=False)
    bench.run(args, cfg, torch.device("cpu"))
    gc.collect()
    assert Counter(destroyed) == {False: 12}


def test_latency_ratios_pair_modes_and_exclude_occupied_rounds():
    samples = {"isoexec": [55., 999., 61.], "vllm": [50., 1., 50.],
               "isoexec_graph": [12., 111., 14.], "vllm_graph": [10., 1., 10.]}
    result = bench.latency_ratios("prefill", samples, [True, False, True])
    assert result["prefill_eager"] == {"ratio": 58 / 50, "min_paired": 55 / 50, "max_paired": 61 / 50, "rounds": 2}
    assert result["prefill_graph"] == {"ratio": 13 / 10, "min_paired": 12 / 10, "max_paired": 14 / 10, "rounds": 2}
    assert bench.latency_ratios("decode", samples, [False] * 3) == {"decode_graph": None}


def test_rollout_scheduled_prefill_and_outer_graph_rows(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in [
        dict(event="replay", mode="PIECEWISE", requests={"a": 21, "b": 3}),
        dict(event="replay", mode="PIECEWISE", requests={"a": 46}, captured_tokens=64),
        dict(event="replay", mode="FULL", requests={"a": 1, "b": 1, "c": 1}, captured_tokens=4),
    ]))
    scheduled, graphs = bench.replay_sizes([path], [4, 32, 64])
    assert scheduled == {"decode": {4: 1}, "prefill": {24: 1, 46: 1}}
    assert graphs == {"decode": {4: 1}, "prefill": {32: 1, 64: 1}}
    assert bench.replay_sizes([path])[1]["prefill"] == {64: 1}


def test_native_dispatch_is_restored(monkeypatch):
    """ATen CUDA override removal/restoration uses only dispatcher metadata and needs no GPU."""
    from isoexec.models.deepseek_v4_1_flash import providers
    from isoexec.ops.mm import mm_runtime_seam

    bindings = bench.BenchmarkBindings
    stock = object()
    selected = object()
    module = SimpleNamespace(matmul_persistent=stock)
    monkeypatch.setattr(mm_runtime_seam, "_runtime_module", lambda: module)
    monkeypatch.setattr(providers, "_GEMM_LIB", None)
    def register():
        lib = torch.library.Library("aten", "IMPL")
        for name in bindings.operators:
            lib.impl(name, lambda *args, **kwargs: None, "CUDA")
        providers._GEMM_LIB = lib
        module.matmul_persistent = selected
    monkeypatch.setattr(providers, "install_projection_gemm", register)
    env = bindings()
    for _ in range(2):
        env.isoexec()
        assert env._dispatch() != env.dispatch and module.matmul_persistent is selected
        env.native()
        assert env._dispatch() == env.dispatch and module.matmul_persistent is stock
    # A child operator can install a provider individually from inside a graph's host break.
    register()
    env.native()
    assert env._dispatch() == env.dispatch and module.matmul_persistent is stock


@pytest.mark.parametrize("tactic,valid", [([7, 62], True), (range(2, 4), True), (-1, False), ([-1, -1], False)])
def test_observe_native_runtime_tactic(monkeypatch, tactic, valid):
    tuner = SimpleNamespace(choose_one=lambda *args: ("MoERunner", tactic))
    monkeypatch.setattr(bench.AutoTuner, "get", lambda: tuner)
    def forward():
        return tuner.choose_one("flashinfer::trtllm_bf16_moe")

    if valid:
        assert json.loads(json.dumps(bench.native_bf16_tactic(forward))) == list(tactic)
    else:
        with pytest.raises(RuntimeError, match="requires a tuned"):
            bench.native_bf16_tactic(forward)
