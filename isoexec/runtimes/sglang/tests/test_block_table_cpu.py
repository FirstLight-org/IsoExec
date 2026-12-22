"""Page IDs and temporary storage when gathering SGLang's request-to-token table."""

import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from isoexec.runtimes.sglang._inputs import _block_table


@pytest.mark.parametrize("page_size", [1, 2, 3, 16, 64])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("partial_page", [False, True])
def test_pages_preserve_request_order_padding_and_noncontiguous_source(page_size, dtype, partial_page):
    page_ids = torch.tensor([[0, 0, 0], [9, 3, 17], [2, 23, 5]], dtype=dtype)
    tokens = (page_ids[:, :, None] * page_size + torch.arange(page_size, dtype=dtype)).flatten(1)
    tokens[0].fill_(-1)  # Padding row keeps SGLang's negative token sentinel.
    if page_size > 1:
        tokens[:, 1::page_size] = 999999  # Interior tokens do not name a page.
    if partial_page and page_size > 1:
        tokens = tokens[:, : -(page_size // 2)]
    # Keep the request table strided too, so the gather cannot assume dense rows.
    backing = torch.stack((tokens, torch.full_like(tokens, -99)), dim=-1).flatten(1)
    source = backing[:, ::2]
    rows = torch.tensor([2, 0, 1, 2], dtype=torch.int64)

    table = _block_table(source, rows, 3, page_size)

    expected = torch.tensor([[2, 23, 5], [-1, -1, -1], [9, 3, 17], [2, 23, 5]], dtype=torch.int32)
    assert torch.equal(table, expected)
    assert table.dtype == torch.int32 and table.device == source.device
    assert table.is_contiguous()
    assert source.shape[1] == tokens.shape[1]


@pytest.mark.parametrize("page_size", [1, 2, 3, 16, 64])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_page_table_neither_aliases_nor_mutates_request_storage(page_size, dtype):
    source = torch.arange(4 * 193, dtype=dtype).view(4, 193)
    rows = torch.tensor([3, 0, 1, 3], dtype=torch.int64)
    original_source, original_rows = source.clone(), rows.clone()
    pages = (source.shape[1] + page_size - 1) // page_size
    table = _block_table(source, rows, pages, page_size)
    reference = original_source[original_rows, : pages * page_size]
    reference = (reference if page_size == 1 else reference[:, ::page_size] // page_size).to(torch.int32)
    assert torch.equal(table, reference)
    assert torch.equal(source, original_source) and torch.equal(rows, original_rows)
    assert table.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()

    source.fill_(-1)
    rows.fill_(2)
    assert torch.equal(table, reference)
    table.fill_(77)
    assert torch.equal(source, torch.full_like(source, -1))
    assert torch.equal(rows, torch.full_like(rows, 2))


@pytest.mark.parametrize("rows,pages", [([], 3), ([2, 0], 0), ([2, 0], 2)])
def test_empty_requests_empty_pages_and_shorter_context(rows, pages):
    source = torch.tensor([[0, 1, 16, 17, 32, 33], [48, 49, 64, 65, 80, 81],
                           [96, 97, 112, 113, 128, 129]], dtype=torch.int32)
    row_ids = torch.tensor(rows, dtype=torch.int64)
    table = _block_table(source, row_ids, pages, 2)
    expected = torch.tensor([[0, 8, 16], [24, 32, 40], [48, 56, 64]], dtype=torch.int32)
    assert torch.equal(table, expected.index_select(0, row_ids)[:, :pages])
    assert table.shape == (len(rows), pages)
    assert table.is_contiguous()


@pytest.fixture
def step_modules(monkeypatch):
    """Provide the native interfaces step_state reads without importing CUDA-only dependencies."""
    @dataclass
    class KVWriteLoc:
        loc: torch.Tensor
        physical: bool = False

        @classmethod
        def for_batch(cls, batch):
            return cls(batch.out_cache_loc, physical=batch.out_cache_loc_is_physical)

    memory = ModuleType("sglang.srt.mem_cache.memory_pool")
    memory.KVWriteLoc = KVWriteLoc
    forward = ModuleType("sglang.srt.model_executor.forward_context")
    runtime = ModuleType("sglang.srt.runtime_context")
    parallel = ModuleType("sglang.srt.distributed.parallel_state")
    for module in (memory, forward, runtime, parallel):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def install(source, dcp_size=1, rank=0):
        backend = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=source), token_to_kv_pool=object())
        forward.get_attn_backend = lambda: backend
        runtime.get_parallel = lambda: SimpleNamespace(attn_dcp_size=dcp_size)
        parallel.get_dcp_group = lambda: SimpleNamespace(world_size=dcp_size, rank_in_group=rank)
        return backend

    return install


@pytest.mark.parametrize("mode,cp_prefill", [("DECODE", False), ("EXTEND", False), ("EXTEND", True)])
def test_step_state_preserves_page_ids_for_decode_extend_and_prefill_cp(step_modules, mode, cp_prefill):
    from isoexec.runtimes.sglang._inputs import step_state

    source = torch.arange(4 * 48, dtype=torch.int32).view(4, 48)[:, :35]
    source[0].zero_()  # SGLang's graph padding request row.
    backend = step_modules(source)
    rows, lengths = torch.tensor([3, 0, 1], dtype=torch.int32), [35, 1, 17]
    queries = [1, 1, 1] if mode == "DECODE" else lengths
    tokens = sum(queries)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(name=mode), batch_size=3, input_ids=torch.zeros(tokens, dtype=torch.int64),
        positions=torch.arange(tokens), req_pool_indices=rows, seq_lens=torch.tensor(lengths), seq_lens_cpu=lengths,
        extend_seq_lens_cpu=queries, extend_prefix_lens_cpu=[0, 0, 0], out_cache_loc=torch.arange(tokens),
        out_cache_loc_is_physical=False,
    )

    state = step_state(batch, page_size=16, cp_prefill=cp_prefill)

    assert torch.equal(state.block_table, torch.tensor([[9, 10, 11], [0, 0, 0], [3, 4, 5]], dtype=torch.int32))
    assert state.block_table.is_contiguous()
    assert state.mode == mode.lower() and state.cp_prefill == cp_prefill
    assert state.query_lens == tuple(queries)
    assert state.max_k == (48 if mode == "DECODE" else 35)
    assert state.kv_pool is backend.token_to_kv_pool
    assert state.write_loc.loc is batch.out_cache_loc


@pytest.mark.parametrize("mode", ["DECODE", "EXTEND"])
@pytest.mark.parametrize("rank", [0, 1])
def test_dcp_retains_its_dense_page_table_without_unused_gather(step_modules, monkeypatch, mode, rank):
    from isoexec.runtimes.sglang import _inputs

    source = torch.arange(4 * 48, dtype=torch.int32).view(4, 48)
    step_modules(source, dcp_size=2, rank=rank)
    lengths = [17, 5]
    queries = [1, 1] if mode == "DECODE" else lengths
    tokens = sum(queries)
    positions = torch.tensor([16, 4]) if mode == "DECODE" else torch.cat([torch.arange(n) for n in lengths])
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(name=mode), batch_size=2, input_ids=torch.zeros(tokens, dtype=torch.int64),
        positions=positions, req_pool_indices=torch.tensor([2, 1], dtype=torch.int32),
        seq_lens=torch.tensor(lengths), seq_lens_cpu=lengths, extend_seq_lens_cpu=queries,
        extend_prefix_lens_cpu=[0, 0], out_cache_loc=torch.arange(tokens), out_cache_loc_is_physical=False,
    )

    def unused(*args, **kwargs):
        raise AssertionError("DCP must use the dense table built by _dcp_plan")

    monkeypatch.setattr(_inputs, "_block_table", unused)
    state = _inputs.step_state(batch, page_size=16)

    assert state.block_table is state.dcp.block_table
    assert torch.equal(state.block_table, torch.tensor([[0, 1], [2, 3]], dtype=torch.int32))
    assert torch.equal(state.write_loc.loc, batch.out_cache_loc // 2)
    assert torch.equal(state.dcp.write_mask, positions % 2 == rank)
    assert state.dcp.total == 48


class _AllocatedStorage(TorchDispatchMode):
    def __init__(self, *inputs):
        super().__init__()
        self.seen = {tensor.untyped_storage().data_ptr() for tensor in inputs}
        self.bytes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in tree_leaves(output):
            if not isinstance(tensor, torch.Tensor):
                continue
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in self.seen:
                self.seen.add(storage.data_ptr())
                self.bytes.append(storage.nbytes())
        return output


def test_intermediate_storage_scales_with_pages_instead_of_context_tokens():
    source = torch.arange(4 * 16384, dtype=torch.int32).view(4, 16384)
    rows = torch.arange(400, dtype=torch.int64) % 4
    allocations = _AllocatedStorage(source, rows)
    with allocations:
        table = _block_table(source, rows, 1024, 16)

    assert table.shape == (400, 1024)
    # A full token-column gather would allocate 26,214,400 bytes here.
    # Every newly allocated tensor is bounded by the 1,638,400-byte page table.
    assert allocations.bytes and max(allocations.bytes) <= table.numel() * table.element_size()
