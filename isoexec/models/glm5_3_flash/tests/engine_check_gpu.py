"""In-process vLLM engine of the GLM-5.3-Flash slice vs the oracle (not collected by pytest: it builds a whole engine).

    python -m isoexec.models.glm5_3_flash.tests.engine_check_gpu [NONE|FULL_DECODE_ONLY]
    env: BATCHED (max_num_batched_tokens, default 4096; 256 splits the prompts into chunks beside decodes),
         NPROMPT, MAXTOK, MAXPROMPT, KV_GIB, MAXSEQS (max_num_seqs, default 16), VARY (1: request i generates
         MAXTOK * (1 + i % 5) // 2 + 1 tokens, so requests finish at different steps; with NPROMPT > MAXSEQS the
         later ones join while others decode), EXPECT_GRAPHS (1: fail unless decode graphs were captured AND
         replayed), DUMP (a file: the sampled tokens and log-prob bits as JSON, for comparing two modes)

Greedy-decodes token-id prompts with ``logprobs=1``; the engine's sampled log-prob bits must equal
``GlmModel.forward_train(...).logprobs`` at the same positions, and every sampled token must be the oracle's argmax.
Prints the engine's own evidence of what ran: vLLM's resolved mode, the capture time, the Model Runner V2 census
(graphs captured, FULL replays, dispatches per mode and size) and this binding's step counters."""
import json, os, sys, time
from pathlib import Path
import torch

MODEL = os.environ["ISOEXEC_GLM53_SLICE"]
MODE = sys.argv[1] if len(sys.argv) > 1 else "NONE"
NPROMPT = int(os.environ.get("NPROMPT", "4")); MAXTOK = int(os.environ.get("MAXTOK", "8"))
BATCHED = int(os.environ.get("BATCHED", "4096")); PREFIX = os.environ.get("PREFIX_CACHING", "0") == "1"

def bits(x): return int(torch.tensor(x, dtype=torch.float32).view(torch.int32))

def main():
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from isoexec.runtimes.environment import resolved_environment
    for k, v in resolved_environment(MODEL).items():
        os.environ.setdefault(k, v)
    from vllm import LLM, SamplingParams
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.vllm.registration import register_native
    raw = json.loads(Path(MODEL, "config.json").read_text())
    kw = dict(max_model_len=2048, max_num_seqs=int(os.environ.get("MAXSEQS", "16")), kv_cache_memory_bytes=int(float(os.environ.get("KV_GIB", "4")) * 2**30),
              max_num_batched_tokens=BATCHED, enable_prefix_caching=PREFIX, seed=0, gpu_memory_utilization=0.5,
              compilation_config={"mode": 0, "cudagraph_mode": MODE})
    kw = register_native(ModelSource("isoexec.models.glm5_3_flash"), raw, checkpoint=MODEL, engine_kwargs=kw,
                         cudagraph_mode=MODE, enable_chunked_prefill=True)
    print("[CHECK] engine kwargs", {k: v for k, v in kw.items() if k not in ("additional_config",)}, flush=True)
    t0 = time.time()
    llm = LLM(**kw)
    print(f"[CHECK] engine built in {time.time() - t0:.1f} s", flush=True)
    g = torch.Generator().manual_seed(1)
    lens = [int(v) for v in torch.linspace(9, int(os.environ.get("MAXPROMPT", "700")), NPROMPT)]
    prompts = [torch.randint(10, 154000, (n,), generator=g).tolist() for n in lens]
    vary = os.environ.get("VARY", "0") == "1"
    params = [SamplingParams(temperature=0.0, max_tokens=MAXTOK * (1 + i % 5) // 2 + 1 if vary else MAXTOK,
                             ignore_eos=True, logprobs=1) for i in range(NPROMPT)]
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
    rows = [(list(o.outputs[0].token_ids), [bits(d[t].logprob) for t, d in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)]) for o in outs]
    if os.environ.get("DUMP"):
        Path(os.environ["DUMP"]).write_text(json.dumps(rows))
    from isoexec.models.glm5_3_flash import engine as glm_engine, graphs
    from isoexec.models.glm5_3_flash.seams import ep_rungs
    from isoexec.runtimes.vllm.vllm_patches import _V2_GRAPH_STATE as census
    modes = dict(census.get("modes", {}))
    sizes = {m: sorted(v) for m, v in census.get("sizes", {}).items()}
    steps = dict(glm_engine.STEPS, capture_sizes=sorted(glm_engine.STEPS["capture_sizes"]))
    rungs = [(r.ladder, dict(r.chosen)) for r in ep_rungs()]
    print(f"[CHECK] graphs: census captures={census['captures']} replays={census['replays']} dispatch modes={modes} "
          f"sizes per mode={sizes}; binding steps whose Python ran: {steps}; chains {graphs.STATS['chains']} "
          f"(segments {graphs.STATS['segments']}, breaks at replay {graphs.STATS['breaks']}); EP size-class rung sets "
          f"{len(rungs)}{', replays per capacity ' + str(graphs.STATS['rung_replays']) if rungs else ''}", flush=True)
    if os.environ.get("EXPECT_GRAPHS", "0") == "1" and not (census["captures"] > 0 and census["replays"] > 0
                                                             and modes.get("FULL", 0) == census["replays"]):
        print("[CHECK] FAIL: decode graphs were expected to be captured and replayed", flush=True)
        sys.exit(1)
    from isoexec.models.glm5_3_flash import config as gcfg
    from isoexec.models.glm5_3_flash.model import GlmModel
    oracle = GlmModel.load(MODEL, deployment=gcfg.deployment_from_env())
    total = bad = badtok = 0
    for p, (ids, lps) in zip(prompts, rows):
        full = torch.tensor(p + ids).cuda()[None]
        with torch.no_grad():
            logits = oracle.forward_train(full).logits
            n = len(ids)
            sel = logits[len(p) - 1: len(p) - 1 + n]
            tgt = torch.tensor(ids).cuda()
            want = oracle.logprobs(sel, tgt).reshape(-1).view(torch.int32).tolist()
            badtok += int((sel.float().argmax(-1) != tgt).sum())
        total += n; bad += sum(int(a != b) for a, b in zip(lps, want))
    print(f"[CHECK] mode={MODE} batched={BATCHED} prompts={lens} generated={[len(r[0]) for r in rows]} engine vs oracle logprobs: {bad} of {total} differ; "
          f"greedy tokens that are not the oracle's argmax: {badtok}", flush=True)
    sys.exit(0 if bad == 0 and badtok == 0 and total else 1)

from isoexec.models.glm5_3_flash import graphs as _graphs

with _graphs.oom_watch("engine_check_gpu"):          # an out-of-memory is recorded: no capture afterwards in this process
    main()
