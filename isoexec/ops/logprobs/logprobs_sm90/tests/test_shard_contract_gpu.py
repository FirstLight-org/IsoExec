"""Vocab-parallel sampling head contract through the production entry ``ops.shard_sample`` (SM90, one GPU).

The engine serves a production TP > 1 sampling step (temperature 0/1, no top-k/top-p, sampled-token logprob) with
``vllm_patches._v2_shard_sample`` -> ``isoexec.ops.logprobs.shard_sample`` (= logprobs_sm90.ops.shard_sample). Here
every TP rank is a thread holding its contiguous vocabulary shard, and a thread group stands in for the process group
(test_tp_contract_gpu.ThreadGroup: all_gather_into_tensor in rank order, all_reduce SUM in rank order), so the
host code of the entry (shard geometry, column offset, payload layout, collectives, rank sum) runs as in the engine.

* divisible(vocab): at TP 1/2/4/8 every rank returns (token, logprob, rank) equal to the gathered path - vLLM's
  ``gumbel_sample`` on the widened fp32 row, the leaf8 full-row logprob at the token, vLLM's ``_ranks_kernel`` -
  bit for bit, at the production decode rows (64 and 512), with greedy, padding and NaN rows, at scoring temperature
  1 and 0.7.
* batch invariance: a row's result does not depend on the batch it is sampled in (its size, order, neighbours).
* seeded Gumbel determinism: (seed, position) fixes the noise - repeat calls, other rows, other request slots and
  other TP degrees give the same token; the noise moves with the seed and with the position; temperature-0 rows
  ignore the seed.
* request-keyed streams (vllm_patches.patch_vllm_v2_request_seeds): through vLLM's own SamplingStates and the
  wrapped ``Sampler.add_request``, a request's tokens depend on its identity and positions only. Two engine runs
  that differ in arrival order, request slots, batch order, vLLM's random request-id suffix and numpy's global RNG
  give every request the same tokens, on the shard head at TP 1/2/8 and on vLLM's gathered ``gumbel_sample``
  (the declined-step path) alike; vLLM's own seeds (control) do not. Requests sharing one explicit seed (verl's
  full_determinism injection) get distinct streams. The token distribution matches vLLM's ``gumbel_sample``
  (chi-square vs the softmax and vs vLLM's draws).

Run: ``CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=. $PY -m pytest -q isoexec/ops/logprobs/logprobs_sm90/tests/test_shard_contract_gpu.py``
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest
import torch

from isoexec.ops._testing import bitwise_equal

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                                reason="needs an SM90 device")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_lp90_{name}", pathlib.Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TP = _sibling("test_tp_contract_gpu")
_SS = _sibling("test_shard_sample_gpu")
thread_dist = _TP.thread_dist  # the autouse fixture: torch.distributed calls on a ThreadGroup go to the threads
run_ranks = _TP.run_ranks

DEV = "cuda"
V = 248320


def _nan_col():
    from isoexec.runtimes.vllm.vllm_patches import vllm_all_nan_column

    if not hasattr(_nan_col, "v"):
        _nan_col.v = vllm_all_nan_column(V, torch.device(DEV))
    return _nan_col.v


def entry(x, world, req, rtemp, seeds, pos, temperature=None):
    """ops.shard_sample on `world` thread ranks; asserts every rank agrees and returns rank 0's outputs."""
    from isoexec.ops import logprobs as iso_lp

    width = V // world

    def fn(r, group):
        local = x[:, r * width:(r + 1) * width].contiguous()
        return iso_lp.shard_sample(local, group=None if world == 1 else group, req_of_row=req, req_temperature=rtemp,
                                   req_seed=seeds, row_pos=pos, nan_col=_nan_col(), temperature=temperature)

    outs = run_ranks(world, fn)
    for o in outs[1:]:
        for a, b in zip(o, outs[0]):
            assert bitwise_equal(a, b), "TP ranks disagree"
    return outs[0]


def batch(rows, *, seed=0, greedy_every=0, pad_every=0, nan_rows=()):
    x, req, rtemp, seeds, pos = _SS._batch(rows, seed=seed, greedy_every=greedy_every, pad_every=pad_every)
    for r in nan_rows:
        x[r] = float("nan")
    return x, req, rtemp, seeds, pos


def same(got, ref, what):
    for name, a, b in zip(("token", "logprob", "rank"), got, ref):
        assert bitwise_equal(a, b), (what, name, (a != b).nonzero()[:5].tolist())


@pytest.mark.parametrize("rows", [64, 512])
def test_divisible_vocab_tp_1_2_4_8(rows):
    x, req, rtemp, seeds, pos = batch(rows, seed=rows, greedy_every=5, pad_every=11, nan_rows=(3,))
    x[7, 1000] = 90.0                                        # a dominant column
    x[9, :] = 0.0                                            # a flat row: the noise alone decides
    x[10, 31039] = x[10, 31040] = 40.0                       # a tie across a leaf (and TP 8 shard) boundary
    for temperature in (None, torch.tensor([0.7], device=DEV)):
        ref = _SS._reference(x, req, rtemp, seeds, pos, temperature)
        for world in (1, 2, 4, 8):
            same(entry(x, world, req, rtemp, seeds, pos, temperature), ref, (rows, world, temperature))


def test_bf16_equals_widened_fp32():
    x, req, rtemp, seeds, pos = batch(64, seed=5, greedy_every=4)
    for world in (2, 8):
        same(entry(x, world, req, rtemp, seeds, pos), entry(x.float(), world, req, rtemp, seeds, pos), world)


def test_batch_invariance():
    """A row's (token, logprob, rank) is the same alone, in any order, in a subset and inside a larger batch."""
    x, req, rtemp, seeds, pos = batch(64, seed=21, greedy_every=6)
    big, breq, brtemp, bseeds, bpos = batch(512, seed=22)
    for world in (1, 4, 8):
        full = entry(x, world, req, rtemp, seeds, pos)
        perm = torch.randperm(64, generator=torch.Generator().manual_seed(world)).to(DEV)
        got = entry(x[perm], world, req[perm], rtemp, seeds, pos[perm])
        same(got, [t[perm] for t in full], ("permuted", world))
        sub = torch.arange(0, 64, 3, device=DEV)
        same(entry(x[sub], world, req[sub], rtemp, seeds, pos[sub]), [t[sub] for t in full], ("subset", world))
        for r in (0, 17, 63):
            same(entry(x[r:r + 1], world, req[r:r + 1], rtemp, seeds, pos[r:r + 1]), [t[r:r + 1] for t in full],
                 ("alone", world, r))
        # the 64 rows placed at offset 200 of a 512-row batch of other requests (their request slots appended)
        at = 200
        xx = big.clone()
        xx[at:at + 64] = x
        nb = breq.numel() + 3
        rr = breq.clone()
        rr[at:at + 64] = req + nb
        rt = torch.cat([brtemp, torch.ones(nb - brtemp.numel(), device=DEV), rtemp])
        sd = torch.cat([bseeds, torch.zeros(nb - bseeds.numel(), device=DEV, dtype=torch.int64), seeds])
        pp = bpos.clone()
        pp[at:at + 64] = pos
        got = entry(xx, world, rr, rt, sd, pp)
        same([t[at:at + 64] for t in got], full, ("inside 512", world))


def test_seeded_gumbel_determinism():
    flat = torch.zeros(64, V, device=DEV, dtype=torch.bfloat16)   # every column ties: the noise picks the token
    req = torch.arange(64, device=DEV, dtype=torch.int32)
    rtemp = torch.ones(64, device=DEV)
    pos = torch.full((64,), 123, device=DEV, dtype=torch.int64)
    one_seed = torch.full((64,), 987654321, device=DEV, dtype=torch.int64)
    tok = entry(flat, 4, req, rtemp, one_seed, pos)[0]
    # same (seed, pos) in 64 rows / request slots: one token; again on a repeat call and at TP 1 and 8
    assert int(tok.unique().numel()) == 1
    for world in (1, 4, 8):
        assert bitwise_equal(entry(flat, world, req, rtemp, one_seed, pos)[0], tok)
    # the noise moves with the seed (64 distinct seeds: distinct tokens) and with the position
    seeds = torch.arange(64, device=DEV, dtype=torch.int64) * 7919 - 2 ** 40
    by_seed = entry(flat, 4, req, rtemp, seeds, pos)[0]
    assert int(by_seed.unique().numel()) >= 60
    by_pos = entry(flat, 4, req, rtemp, one_seed, torch.arange(64, device=DEV, dtype=torch.int64))[0]
    assert int(by_pos.unique().numel()) >= 60
    # it is vLLM's noise: gumbel_sample with the same (seed, pos) picks the same tokens
    ref = _SS._vllm_gumbel().gumbel_sample(flat.float(), req, rtemp, seeds, pos, apply_temperature=False,
                                           is_drafting=False)
    assert bitwise_equal(by_seed, ref)
    # temperature-0 rows: the plain argmax (lowest column on ties), whatever the seed
    greedy = torch.zeros(64, device=DEV)
    for s in (seeds, one_seed):
        assert bool((entry(flat, 8, req, greedy, s, pos)[0] == 0).all())


# ------------------------------------------------------------------------------- request-keyed Gumbel streams
class _Engine:
    """One engine's per-request sampling state, as Model Runner V2 keeps it: vLLM's own SamplingStates, slots
    handed out in arrival order, vLLM's internal request id (client id + '-' + 8 random hex characters), and
    ``Sampler.add_request`` wrapped by patch_vllm_v2_request_seeds (keyed=True) or vLLM's own (keyed=False)."""

    def __init__(self, keyed, *, run, engine_seed=1234, slots=1031):   # prime: slot i*7+offset never repeats
        import numpy as np
        from vllm.v1.worker.gpu.sample.states import SamplingStates

        from isoexec.runtimes.vllm import vllm_patches as vp

        np.random.seed(1000 + run)                # vLLM draws unseeded requests' seeds from numpy's global RNG
        self.states = SamplingStates(slots, V)
        self.sampling_states = self.states
        self.req_states = type("R", (), {"index_to_req_id": {}})()
        self._isoexec_engine_seed = engine_seed
        add = lambda self, i, sp: self.sampling_states.add_request(i, sp)  # noqa: E731
        self._add = vp._make_vllm_v2_request_seed_add_request(add, True) if keyed else add
        self.slot, self.rng, self.slots = {}, torch.Generator().manual_seed(77 + run), slots
        self.offset = 13 * run

    def arrive(self, keys, seed=None):
        from vllm import SamplingParams

        for key in keys:
            slot = (len(self.slot) * 7 + self.offset) % self.slots
            suffix = "".join("0123456789abcdef"[int(i)] for i in torch.randint(0, 16, (8,), generator=self.rng))
            self.req_states.index_to_req_id[slot] = f"{key}-{suffix}"
            self.slot[key] = slot
            self._add(self, slot, SamplingParams(temperature=1.0, seed=seed))
        self.states.apply_staged_writes()

    def step(self, order, logits, pos, world):
        """(shard head tokens, gathered gumbel_sample tokens) per request key for one step in batch `order`."""
        x = torch.stack([logits[k] for k in order])
        req = torch.tensor([self.slot[k] for k in order], device=DEV, dtype=torch.int32)
        p = torch.tensor([pos[k] for k in order], device=DEV, dtype=torch.int64)
        temp, seeds = self.states.temperature.gpu.to(DEV), self.states.seeds.gpu.to(DEV)
        shard = entry(x, world, req, temp, seeds, p)[0]
        gathered = _SS._vllm_gumbel().gumbel_sample(x.float(), req, temp, seeds, p, apply_temperature=False,
                                                    is_drafting=False)
        assert bitwise_equal(shard, gathered), "shard head and gathered path disagree"
        return {k: int(t) for k, t in zip(order, shard.tolist())}


def _requests(n, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    keys = [f"req-{seed}-{i}" for i in range(n)]
    logits = {k: (torch.randn(V, device=DEV, generator=g) * 2.0).to(torch.bfloat16) for k in keys}
    prompt = {k: int(17 + 31 * i) for i, k in enumerate(keys)}
    return keys, logits, prompt


def _two_runs(keyed, world, keys, logits, prompt, steps=3):
    """Run A: arrival and batch in key order. Run B: arrival reversed, every step's batch shuffled, other slots,
    suffixes and numpy RNG. Returns per-run {(key, step): token}."""
    out = []
    for run in (0, 1):
        eng = _Engine(keyed, run=run)
        eng.arrive(keys if run == 0 else keys[::-1])
        got = {}
        for s in range(steps):
            order = list(keys)
            if run == 1:
                order = [keys[i] for i in torch.randperm(len(keys), generator=torch.Generator().manual_seed(s))]
            tok = eng.step(order, logits, {k: prompt[k] + s for k in keys}, world)
            got.update({(k, s): t for k, t in tok.items()})
        out.append(got)
    return out


@pytest.mark.parametrize("world", [1, 2, 8])
def test_permuted_batch_same_tokens_per_request(world):
    keys, logits, prompt = _requests(48, seed=world)
    a, b = _two_runs(True, world, keys, logits, prompt)
    diff = [k for k in a if a[k] != b[k]]
    assert not diff, f"request-keyed streams moved with the batch at {diff[:6]}"
    # control: vLLM's own seeds follow arrival order and numpy's RNG, so most requests draw other tokens
    a0, b0 = _two_runs(False, world, keys, logits, prompt, steps=1)
    assert sum(a0[k] != b0[k] for k in a0) >= len(a0) // 2


def test_shared_explicit_seed_gets_distinct_streams():
    keys = [f"det-{i}" for i in range(32)]
    flat = {k: torch.zeros(V, device=DEV, dtype=torch.bfloat16) for k in keys}   # the noise picks the token
    pos = {k: 500 for k in keys}
    eng = _Engine(True, run=0)
    eng.arrive(keys, seed=7)
    tok = eng.step(keys, flat, pos, 2)
    assert len(set(tok.values())) >= 28
    again = _Engine(True, run=1)                       # other arrival / slots / suffixes: same streams
    again.arrive(keys[::-1], seed=7)
    assert again.step(keys[::-1], flat, pos, 2) == tok
    other = _Engine(True, run=0)                       # the explicit seed still selects the stream
    other.arrive(keys, seed=8)
    assert sum(other.step(keys, flat, pos, 2)[k] != tok[k] for k in keys) >= 28
    vllm = _Engine(False, run=0)                       # vLLM: one seed, one position -> one token for all 32
    vllm.arrive(keys, seed=7)
    assert len(set(vllm.step(keys, flat, pos, 2).values())) == 1


def test_request_seed_distribution_matches_vllm():
    """16384 draws of an 8-outcome row (outcomes in every shard), one request each: the request-keyed streams vs the
    softmax and vs vLLM's own seeds through vLLM's gumbel_sample; chi-square, 7 dof, critical 24.32 (p = 1e-3)."""
    import math

    probs = torch.tensor([0.3, 0.2, 0.15, 0.1, 0.1, 0.07, 0.05, 0.03], dtype=torch.float64)
    cols = [j * (V // 8) + 977 * j + 5 for j in range(8)]
    row = torch.full((V,), -1.0e4, device=DEV)
    row[cols] = torch.log(probs).float().to(DEV)
    row = row.to(torch.bfloat16)
    eff = torch.softmax(row.double()[cols], 0).cpu()   # the bf16-rounded row's own distribution
    n, chunk = 16384, 1024
    counts = {"keyed": torch.zeros(8, dtype=torch.float64), "vllm": torch.zeros(8, dtype=torch.float64)}
    lut = torch.full((V,), -1, dtype=torch.long)
    lut[cols] = torch.arange(8)
    for keyed in (True, False):
        eng = _Engine(keyed, run=5)
        for c in range(n // chunk):
            keys = [f"stat-{c}-{i}" for i in range(chunk)]
            eng.slot.clear()
            eng.arrive(keys)
            x = row.expand(chunk, V).contiguous()
            req = torch.tensor([eng.slot[k] for k in keys], device=DEV, dtype=torch.int32)
            pos = torch.full((chunk,), 4242, device=DEV, dtype=torch.int64)
            temp, seeds = eng.states.temperature.gpu.to(DEV), eng.states.seeds.gpu.to(DEV)
            if keyed:
                tok = entry(x, 1, req, temp, seeds, pos)[0]
            else:
                tok = _SS._vllm_gumbel().gumbel_sample(x.float(), req, temp, seeds, pos, apply_temperature=False,
                                                       is_drafting=False)
            j = lut[tok.cpu()]
            assert bool((j >= 0).all())
            counts["keyed" if keyed else "vllm"] += torch.bincount(j, minlength=8).double()

    def gof(obs):
        exp = eff * n
        return float(((obs - exp) ** 2 / exp).sum())
    k, v = counts["keyed"], counts["vllm"]
    tot = k + v
    homo = float((((k - tot / 2) ** 2 + (v - tot / 2) ** 2) / (tot / 2)).sum())   # equal sample sizes
    assert gof(k) < 24.32 and gof(v) < 24.32 and homo < 24.32, (gof(k), gof(v), homo, k.tolist(), v.tolist())
    assert math.isclose(float(k.sum()), n)
