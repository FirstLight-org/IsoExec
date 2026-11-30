"""A cached SM100 GDN prefix and full recomputation have identical continuations on two live layers."""

import torch

from isoexec.ops.gdn.conv_sm100 import integration
from isoexec.ops.gdn.gdn_cpr_sm100 import engine_state as engine
from isoexec.ops.gdn.gdn_cpr_sm100.tests._fixtures import SM100, biteq, ids, make, state_equal

pytestmark = SM100


def test_adopt_republish_and_decode_after_row_reuse(monkeypatch):
    for name, value in {"ISOEXEC_GDN_KERNEL": "cpr", "ISOEXEC_GDN_NATIVE_KERNELS": "1",
                        "ISOEXEC_GDN_NATIVE_STATE": "0", "ISOEXEC_GDN_CPR_SLEEP": "0",
                        "ISOEXEC_GDN_CHUNKED_PREFILL": "1", "ISOEXEC_GDN_CPR_APC": "shm"}.items():
        monkeypatch.setenv(name, value)
    integration.install()
    length, hk, hv = 133, 2, 4
    layers, inputs, cold = [], [], []
    for index in range(2):
        data = make([length], hk, hv, seed=index + 3)
        x = torch.cat([data[key].flatten(1) for key in ("q", "k", "v")], dim=1).contiguous()
        gen = torch.Generator(device="cuda").manual_seed(21 + index)
        weight = (0.2 * torch.randn(x.shape[1], 4, device="cuda", generator=gen)).bfloat16()
        layer = engine.build_cpr_sm100_gdn(max_num_seqs=4, chunk_size=64, conv_weight=weight,
                                           conv_bias=None, A_log=data['A_log'], dt_bias=data['dt_bias'],
                                           num_k_heads=hk, head_k_dim=128, num_v_heads=hv, head_v_dim=128,
                                           activation="silu", dtype=torch.bfloat16, device="cuda")
        layers.append(layer)
        inputs.append((x, data['a'], data['b']))
        cold.append(layer.prefill(ids([1]), [1], *inputs[-1], [0, length], has_initial_state=[False]))
        torch.cuda.synchronize()

    def prefill(layer, values, slot, start, end):
        return layer.prefill(ids([slot]), [slot], *(v[start:end] for v in values), [0, end - start],
                             has_initial_state=[start > 0])

    def transfer(source, target, position):
        row = layers[0]._slot2row[source]
        checkpoint, = engine.capture_boundaries(layers, [row], [position])
        assert checkpoint[0].shape == (2, hv, 6 * 128 ** 2)
        for layer in layers:
            assert layer._slot2row[source] == row
            layer.release_slot(source)
            dest, = layer._assign_many([target])
            assert dest == row
            layer.ssm_state[dest].fill_(255)
            layer.conv_state[dest].fill_(float('nan'))
        engine.install_boundaries(layers, [row], [position], [checkpoint])
        for layer in layers:
            assert layer.records.pos[row].eq(position).all() and layer._row_pos[row] == position
        torch.cuda.synchronize()

    for layer, values, baseline in zip(layers, inputs, cold):
        assert biteq(prefill(layer, values, 2, 0, 64), baseline[:64])
    transfer(2, 3, 64)
    for layer, values, baseline in zip(layers, inputs, cold):
        assert biteq(prefill(layer, values, 3, 64, 127), baseline[64:127])
        # The new decode kernel closes this chunk. Its state is the source of the next cache hit.
        step = layer.decode(ids([3]), *(v[127:128].clone() for v in values))
        assert biteq(step, baseline[127:128])
    transfer(3, 4, 128)
    for layer, values, baseline in zip(layers, inputs, cold):
        for t in range(128, length):
            step = layer.decode(ids([4]), *(v[t:t + 1].clone() for v in values))
            assert biteq(step, baseline[t:t + 1])
        cold_row, hit_row = layer._slot2row[1], layer._slot2row[4]
        assert state_equal(layer.records, layer.records, [cold_row], [hit_row])
        assert biteq(layer.conv_state[cold_row], layer.conv_state[hit_row])
    torch.cuda.synchronize()
