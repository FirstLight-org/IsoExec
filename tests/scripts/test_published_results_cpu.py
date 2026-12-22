"""Check the experiment records shipped in the checkout, separate from live cluster checks."""

import json
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[2]
RESULTS = (ROOT / "docs/results", ROOT / "examples/parallelism_matrix/results")
NODE = re.compile(r"node-[0-9]{3}")
DEVICE = re.compile(r"node-[0-9]{3}-gpu-[0-9]+")
GROUP = re.compile(r"(?:trainer|engine)-group-[0-9]+")
UUID = re.compile(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", re.I)
SITE_DOMAIN = re.compile(r"\b[\w.-]+\.(?:edu|internal|cluster\.local)\b", re.I)
PRIVATE_IP = re.compile(r"\b(?:10\.\d+|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d+\.\d+\b")


def check_record(record: dict[str, object]) -> dict[str, object]:
    # Fail without echoing the original values in test output.
    if record.keys() & {"boot_id", "ray_node_id", "ray_actor_id", "pci.bus_id", "uuid", "infiniband",
                         "platform", "slurm", "RAY_ADDRESS", "WANDB_API_KEY", "WANDB_ENTITY", "WANDB_PROJECT"}:
        pytest.fail("Private machine or tracking metadata in published results", pytrace=False)
    for field, pattern in (("host", NODE), ("hostname", NODE), ("gpu_uuid", DEVICE), ("endpoint", GROUP)):
        if field in record and not pattern.fullmatch(str(record[field])):
            pytest.fail(f"Expected a public label for {field}", pytrace=False)
    devices = record.get("gpus")
    if isinstance(devices, list):
        for gpu in devices:
            if not isinstance(gpu, dict) or set(gpu) != {"index", "name"}:
                pytest.fail("Publish only GPU index and model in inventories", pytrace=False)
    return record


@pytest.mark.parametrize("directory", RESULTS, ids=["skyrl", "parallelism-matrix"])
def test_published_results_omit_machine_identifiers(directory: Path):
    for path in directory.rglob("*"):
        if path.suffix not in {".json", ".md", ".csv", ".log", ".out"}:
            continue
        text = path.read_text()
        if UUID.search(text) or SITE_DOMAIN.search(text) or PRIVATE_IP.search(text):
            pytest.fail("Machine identifier or site domain in published results", pytrace=False)
        if path.suffix == ".json":
            json.loads(text, object_hook=check_record)


def test_published_placement_matches_gpu_inventory():
    for path in RESULTS[0].glob("*/comparison.json"):
        report = json.loads(path.read_text(), object_hook=check_record)
        for arm in ("native", "isoexec"):
            cluster = json.loads((path.parent / arm / "cluster.json").read_text(), object_hook=check_record)
            expected = {(node["host"], f"{node['host']}-gpu-{gpu['index']}", gpu["name"])
                        for node in cluster["nodes"] for gpu in node["gpus"]}
            assert len(expected) == report["nodes"] * report["gpus_per_node"]
            placement = report[arm].get("runtime_placement")
            if placement:
                for side in ("trainer", "engine"):
                    ranks = placement[side]["rank_records"]
                    assert len(ranks) == len(expected)
                    assert {(r["hostname"], r["gpu_uuid"], r["gpu_name"]) for r in ranks} == expected
