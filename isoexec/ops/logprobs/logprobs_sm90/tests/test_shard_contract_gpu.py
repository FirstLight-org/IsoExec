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
