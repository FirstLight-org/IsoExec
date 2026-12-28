"""GDN metadata under Model Runner V2: dummy runs, which omit Mamba-family layers, and the KV-cache group that
supplies the slot ids when vLLM splits the mamba layers over several."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

gdn_attn = pytest.importorskip("vllm.v1.attention.backends.gdn_attn")


def _lookup(monkeypatch, metadata, prefix="body.layers.0.mixer.core"):
    from isoexec.runtimes.vllm import gdn_engine_patch as patch

    monkeypatch.setattr(patch, "_GDN_CANON_PREFIX", [])
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata))
    return patch.gdn_metadata(prefix)


def test_v2_warmup_without_any_gdn_metadata_is_metadata_free(monkeypatch):
    assert _lookup(monkeypatch, {"body.layers.3.mixer.core": object()}) is None
    assert _lookup(monkeypatch, None) is None


def test_missing_layer_with_other_gdn_metadata_still_refuses(monkeypatch):
    other = gdn_attn.GDNAttentionMetadata.__new__(gdn_attn.GDNAttentionMetadata)
    monkeypatch.setattr("isoexec.runtimes.vllm.gdn_engine_patch.gdn_alias_active", lambda: False)
    with pytest.raises(KeyError, match="missing while other GDN layers"):
        _lookup(monkeypatch, {"body.layers.1.mixer.core": other})


def test_v2_finished_and_preempted_requests_release_their_private_gdn_rows(monkeypatch):
    # V2 retires finished and preempted requests at the head of execute_model, also on steps that schedule
    # no tokens and never reach prepare_inputs (warmup cleanup); their rows must return to the pool there.
    import isoexec.ops.gdn as gdn
    from isoexec.runtimes.vllm import cpr_apc
    from isoexec.runtimes.vllm import gdn_engine_patch as patch

    block_table = pytest.importorskip("vllm.v1.worker.gpu.block_table")
    model_runner = pytest.importorskip("vllm.v1.worker.gpu.model_runner")
    runner_cls = model_runner.GPUModelRunner
    for cls, name in ((runner_cls, "finish_requests"), (runner_cls, "initialize_kv_cache"),
                      (runner_cls, "prepare_inputs"), (block_table.BlockTables, "append_block_ids")):
        monkeypatch.setattr(cls, name, getattr(cls, name))  # restored on teardown
    seen = []
    monkeypatch.setattr(runner_cls, "finish_requests", lambda self, out: seen.append(out))

    class Pool:
        def __init__(self):
            self.released = []

        def release_slot(self, slot):
            self.released.append(slot)

    pools = [Pool(), Pool()]
    monkeypatch.setenv("ISOEXEC_GDN_CPR_APC", "shm")
    monkeypatch.setattr(cpr_apc, "REQUEST_TOKENS", {})
    monkeypatch.setattr(gdn, "CPR_LAYERS", pools)
    monkeypatch.setattr(patch, "_DRIVER_SLOT_BY_REQ", {"done": 7, "preempted": 8, "live": 9})
    assert patch._install_v2_driver()

    start = SimpleNamespace(finished_req_ids=set(), preempted_req_ids=set(),
                            scheduled_new_reqs=[SimpleNamespace(req_id=rid, prefill_token_ids=[1, 2])
                                                for rid in patch._DRIVER_SLOT_BY_REQ])
    runner_cls.finish_requests(object(), start)
    assert set(cpr_apc.REQUEST_TOKENS) == {"done", "preempted", "live"}
    out = SimpleNamespace(finished_req_ids={"done", "never-prefilled"}, preempted_req_ids={"preempted"},
                          total_num_scheduled_tokens=0)
    runner_cls.finish_requests(object(), out)
    assert seen == [start, out]
    assert [p.released for p in pools] == [[7, 8], [7, 8]]
    assert patch._DRIVER_SLOT_BY_REQ == {"live": 9}
    assert set(cpr_apc.REQUEST_TOKENS) == {"live"}
    # A new request may reuse an id in the very step retiring the old one.
    reuse = SimpleNamespace(finished_req_ids={"live"}, preempted_req_ids=set(),
                            scheduled_new_reqs=[SimpleNamespace(req_id="live", prefill_token_ids=[3])])
    runner_cls.finish_requests(object(), reuse)
    assert cpr_apc.REQUEST_TOKENS["live"].tolist() == [3]


def _hybrid_runner(first: int, last: int, rows: int = 2):
    """One pipeline stage ``[first, last)`` of a 24-layer hybrid model (three GDN layers, then one attention), with
    vLLM's grouping of it: the attention layers in group 0 and the model's GDN layers dealt round-robin over groups
    1-3, each stage keeping its own layers. Every group has its own block table, with its own slot ids."""
    import numpy as np
    import torch
    from vllm.v1.kv_cache_interface import MambaSpec

    def local(layers):
        return [f"body.layers.{i}.mixer.core" for i in layers if first <= i < last]

    gdn = [i for i in range(24) if i % 4 != 3]
    mamba = MambaSpec(block_size=4096, shapes=((4, 8),), dtypes=(torch.float32,))
    groups = [SimpleNamespace(kv_cache_spec=object(), layer_names=local(range(3, 24, 4)))]
    groups += [SimpleNamespace(kv_cache_spec=mamba, layer_names=local(gdn[j::3])) for j in range(3)]
    tables = [SimpleNamespace(block_table=SimpleNamespace(np=np.arange(rows)[:, None] + 100 * j))
              for j in range(len(groups))]
    return SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(mamba_cache_mode="none")),
        input_batch=SimpleNamespace(block_table=SimpleNamespace(block_tables=tables)))


@pytest.fixture
def slot_source(monkeypatch):
    """The module's lazily resolved group state, empty as in a new worker process, with the alias on."""
    from isoexec.runtimes.vllm import gdn_engine_patch as patch

    monkeypatch.delenv("ISOEXEC_GDN_GROUP_ALIAS", raising=False)
    monkeypatch.setattr(patch, "gdn_alias_active", lambda: True)
    for name in ("_MAMBA_GROUP", "_ALIGN_BS", "_GDN_CANON_PREFIX"):
        monkeypatch.setattr(patch, name, [])
    monkeypatch.setattr(patch, "_gdn_groups_resolved", False)
    return patch


# PP4 of 24 layers: stages 1 and 3 start in group 3, which is not the first mamba group.
@pytest.mark.parametrize("first,last,group", [(0, 24, 1), (0, 6, 1), (6, 12, 3), (12, 18, 1), (18, 24, 3)])
@pytest.mark.parametrize("fetched", [True, False], ids=["after-the-first-fetch", "before-any-fetch"])
def test_slot_ids_come_from_the_group_of_the_stages_first_gdn_layer(slot_source, first, last, group, fetched):
    runner = _hybrid_runner(first, last)
    canonical = f"body.layers.{first}.mixer.core"
    assert canonical in runner.kv_cache_config.kv_cache_groups[group].layer_names
    if fetched:
        slot_source._GDN_CANON_PREFIX.append(canonical)  # what gdn_metadata records at the first GDN layer
    slot_source.resolve_gdn_groups(runner)
    assert slot_source._slot_ids(runner, None, 2, [0, 0]).tolist() == [100 * group, 100 * group + 1]


@pytest.mark.parametrize("per_layer", [False, True])
@pytest.mark.parametrize("aligned", [False, True])
def test_slot_ids_follow_cache_layout_across_block_boundary(slot_source, per_layer, aligned):
    import numpy as np

    runner = _hybrid_runner(6, 12)
    groups = runner.kv_cache_config.kv_cache_groups
    if per_layer:
        for i, group in enumerate(groups):
            specs = dict.fromkeys(group.layer_names, group.kv_cache_spec)
            groups[i] = SimpleNamespace(kv_cache_specs=specs, block_size=4096)
        groups[1].kv_cache_specs["body.layers.0.attn"] = object()
        groups[2].kv_cache_specs.clear()
        runner.vllm_config.cache_config = SimpleNamespace(enable_prefix_caching=aligned)
    else:
        runner.vllm_config.cache_config.mamba_cache_mode = "align" if aligned else "none"

    batch = runner.input_batch
    batch.req_ids = ["a", "b"]
    batch.block_table.block_tables[3].block_table.np = np.array([[300, 400], [301, 401]])
    scheduled = SimpleNamespace(num_scheduled_tokens={"a": 1, "b": 1})
    slot_source.resolve_gdn_groups(runner)
    slots = slot_source._slot_ids(runner, scheduled, 2, [4095, 4096])
    assert slots.tolist() == [300, 401 if aligned else 301]


def test_legacy_empty_groups_still_trigger_multi_group_guard(slot_source, monkeypatch):
    runner = _hybrid_runner(6, 7)  # Only group 3 has a local GDN layer.
    assert slot_source._mamba_group_index(runner) == 3
    monkeypatch.setenv("ISOEXEC_GDN_GROUP_ALIAS", "0")
    with pytest.raises(RuntimeError, match="3 KV-cache groups"):
        slot_source.resolve_gdn_groups(runner)


def test_layers_order_by_number_not_by_name(slot_source):
    runner = _hybrid_runner(6, 12)  # groups 1-3 hold layers [8], [9] and [6, 10]
    groups = runner.kv_cache_config.kv_cache_groups
    groups[3].layer_names = [name for name in groups[3].layer_names if ".6." not in name]
    assert slot_source._mamba_group_index(runner) == 1, "8 comes before 10"


def test_a_canonical_layer_in_no_group_is_refused_by_name_on_every_step(slot_source):
    runner = _hybrid_runner(6, 12)
    slot_source._GDN_CANON_PREFIX.append("model.layers.6.mixer.core")  # not a name vLLM grouped
    for _step in range(2):
        with pytest.raises(RuntimeError, match=r"canonical GDN layer 'model\.layers\.6\.mixer\.core' .* is NOT in "
                                               r"the driver's slot-id source group 1 \(\['body\.layers\.8\."):
            slot_source.resolve_gdn_groups(runner)


def test_a_single_mamba_group_is_one_slot_id_space_whatever_the_layer_is_called(slot_source):
    runner = _hybrid_runner(6, 12)
    groups = runner.kv_cache_config.kv_cache_groups
    groups[1].layer_names, groups[2].kv_cache_spec, groups[3].kv_cache_spec = ["a", "b"], object(), object()
    slot_source._GDN_CANON_PREFIX.append("model.layers.6.mixer.core")
    slot_source.resolve_gdn_groups(runner)
    assert slot_source._slot_ids(runner, None, 2, [0, 0]).tolist() == [100, 101]


def test_no_mamba_group_at_all_is_still_refused(slot_source):
    runner = _hybrid_runner(6, 12)
    for group in runner.kv_cache_config.kv_cache_groups:
        group.kv_cache_spec = object()
    with pytest.raises(RuntimeError, match="no MambaSpec kv-cache group found"):
        slot_source._slot_ids(runner, None, 2, [0, 0])
