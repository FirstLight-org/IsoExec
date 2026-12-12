import json

import pytest
import torch
from safetensors.torch import save_file

from isoexec.schema import ShardError
from isoexec.storage import CheckpointStore


def _index(path, weight_map):
    (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


def test_an_indexed_directory_reads_each_key_from_the_file_the_index_names(tmp_path):
    # a slice next to a release shard: the shard also holds keys the slice carries, the index takes one table from it
    save_file({"a": torch.zeros(2), "b": torch.ones(3)}, tmp_path / "slice.safetensors")
    save_file({"b": torch.full((3,), 7.0), "table": torch.arange(4.0)}, tmp_path / "shard.safetensors")
    _index(tmp_path, {"a": "slice.safetensors", "b": "slice.safetensors", "table": "shard.safetensors"})
    store = CheckpointStore(str(tmp_path))
    try:
        assert store.keys() == ["a", "b", "table"]
        assert torch.equal(store.reader("b")[:], torch.ones(3))
        assert torch.equal(store.reader("table")[:], torch.arange(4.0))
    finally:
        store.close()


def test_an_indexed_key_missing_from_its_file_is_refused(tmp_path):
    save_file({"a": torch.zeros(2)}, tmp_path / "slice.safetensors")
    _index(tmp_path, {"a": "slice.safetensors", "b": "slice.safetensors"})
    with pytest.raises(ShardError, match="not in it"):
        CheckpointStore(str(tmp_path))


def test_a_directory_without_an_index_reads_every_file_and_refuses_a_key_two_files_hold(tmp_path):
    save_file({"a": torch.zeros(2)}, tmp_path / "one.safetensors")
    save_file({"c": torch.zeros(1)}, tmp_path / "two.safetensors")
    store = CheckpointStore(str(tmp_path))
    try:
        assert store.keys() == ["a", "c"]
    finally:
        store.close()
    save_file({"a": torch.ones(2)}, tmp_path / "three.safetensors")
    with pytest.raises(ShardError, match="present in two safetensors files"):
        CheckpointStore(str(tmp_path))
