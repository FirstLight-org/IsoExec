"""Request-keyed Gumbel streams (vllm_patches.patch_vllm_v2_request_seeds), host side.

A V2 request's seed becomes request_stream_seed(explicit seed or engine seed, stable_request_key(req_id)): a function
of the request's identity only. The GPU contract (tokens per request across batch orders, both draw paths, the
distribution) is logprobs_sm90/tests/test_shard_contract_gpu.py."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from isoexec.runtimes.vllm import vllm_patches as vp


def _sp(seed=None, extra=None):
    return SimpleNamespace(seed=seed, extra_args=extra)


def test_stable_key_drops_vllms_random_suffix():
    assert vp.stable_request_key("det-7-0a1b2c3d", _sp()) == "det-7"
    assert vp.stable_request_key("3_det-7-ffffffff", _sp()) == "3_det-7"        # parallel-sampling child
    assert vp.stable_request_key("det-7-0a1b2c3d", _sp(), randomized=False) == "det-7-0a1b2c3d"
    assert vp.stable_request_key("abc", _sp()) == "abc"
    assert vp.stable_request_key("det-7-0A1B2C3D", _sp()) == "det-7-0A1B2C3D"   # not vLLM's lowercase hex
    assert vp.stable_request_key("det-7-0a1b2c3d", _sp(extra={vp.REQUEST_KEY_ARG: "uid-9/2"})) == "uid-9/2"


def test_stream_seed_is_a_pure_function_of_base_and_key():
    s = vp.request_stream_seed(1234, "det-7")
    assert s == vp.request_stream_seed(1234, "det-7") and -(2 ** 63) <= s < 2 ** 63
    assert len({vp.request_stream_seed(1234, f"det-{i}") for i in range(1000)}) == 1000
    assert vp.request_stream_seed(1235, "det-7") != s
    assert vp.request_stream_seed(-1, "det-7") == vp.request_stream_seed(2 ** 64 - 1, "det-7")
    # not Python's salted hash: another interpreter with another PYTHONHASHSEED computes the same value
    code = "from isoexec.runtimes.vllm import vllm_patches as vp; print(vp.request_stream_seed(1234, 'det-7'))"
    env = dict(os.environ, PYTHONHASHSEED="12345")
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip().splitlines()[-1]
    assert int(out) == s


class _States:
    def __init__(self, n=8):
        self.seeds = SimpleNamespace(np=np.zeros(n, dtype=np.int64))
        self.seeds_set = np.zeros(n, dtype=bool)

    def add_request(self, i, sp):              # vLLM's own: explicit seed, else numpy's global RNG
        self.seeds_set[i] = sp.seed is not None
        self.seeds.np[i] = sp.seed if sp.seed is not None else np.random.randint(-(2 ** 63), 2 ** 63 - 1)
        return False


def _sampler(ids, engine_seed=99):
    s = SimpleNamespace(sampling_states=_States(), req_states=SimpleNamespace(index_to_req_id=dict(ids)),
                        _isoexec_engine_seed=engine_seed)
    add = vp._make_vllm_v2_request_seed_add_request(lambda self, i, sp: self.sampling_states.add_request(i, sp), True)
    return s, add


def test_add_request_keys_the_slot_seed():
    s, add = _sampler({2: "det-1-0123abcd", 5: "det-2-89abcdef"})
    add(s, 2, _sp())
    add(s, 5, _sp(seed=7))
    add(s, 6, _sp())                                                  # a slot without a request (warm-up)
    st = s.sampling_states
    assert st.seeds.np[2] == vp.request_stream_seed(99, "det-1")     # engine seed for an unseeded request
    assert st.seeds.np[5] == vp.request_stream_seed(7, "det-2")      # the explicit seed, keyed by the request
    assert st.seeds.np[6] != 0 and st.seeds.np[6] not in (st.seeds.np[2], st.seeds.np[5])  # vLLM's draw kept
    assert list(st.seeds_set[[2, 5, 6]]) == [False, True, False]      # vLLM's flag unchanged


def test_arrival_order_slot_and_suffix_do_not_move_the_seed():
    a, add = _sampler({0: "det-1-00000000", 1: "det-2-11111111"})
    np.random.seed(0)
    add(a, 0, _sp())
    add(a, 1, _sp())
    b, _ = _sampler({4: "det-2-22222222", 3: "det-1-33333333"})
    np.random.seed(1)
    add(b, 4, _sp())
    add(b, 3, _sp())
    assert a.sampling_states.seeds.np[0] == b.sampling_states.seeds.np[3]
    assert a.sampling_states.seeds.np[1] == b.sampling_states.seeds.np[4]


def test_flag_off_installs_nothing(monkeypatch):
    monkeypatch.setenv("ISOEXEC_REQUEST_SEED", "0")
    assert vp.request_seed_enabled() is False
    assert vp.patch_vllm_v2_request_seeds() is False


@pytest.mark.parametrize("value", ["1", None])
def test_flag_default_on(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("ISOEXEC_REQUEST_SEED", raising=False)
    else:
        monkeypatch.setenv("ISOEXEC_REQUEST_SEED", value)
    assert vp.request_seed_enabled() is True
