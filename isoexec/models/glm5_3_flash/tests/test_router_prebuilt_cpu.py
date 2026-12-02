"""The GLM prebuilt sweep covers the engine's router (``glm_router``): one signature per router shape at every BF16
deployment, swept at EVERY row count of a step (the MegaGate's launch plan and the two-launch path's GEMM layout follow
the row count with no ceil(M / 16) class theory), so a fresh node loads the router's kernels instead of compiling them."""
import json
from pathlib import Path

from isoexec.models.glm5_3_flash import config as gcfg
from isoexec.models.glm5_3_flash import prebuilt_sweep as ps
from isoexec.models.glm5_3_flash import runtime

FIXTURES = Path(__file__).parent / "fixtures"
DEPLOY = Path(gcfg.__file__).parent / "deploy"


def _router_rows(dep, geom):
    return {key: m for key, m in ps.signatures(geom, dep).items() if json.loads(key)["kind"] == "glm_router"}


def test_every_bf16_deployment_sweeps_its_router_at_every_step_row_count():
    geom = runtime.geometry_of(json.loads((FIXTURES / "slice_l4_config.json").read_text()))
    for name in ("rollout_1x4_bf16", "node4x8_gsm8k_bf16"):
        dep = gcfg.Deployment.load(DEPLOY / f"{name}.json")
        rows = _router_rows(dep, geom)
        assert len(rows) == 1, name
        (key, m), = rows.items()
        row = json.loads(key)
        assert m == ps.bounds(dep)["engine"] and row["inference"] is True
        assert (row["experts"], row["hidden"], row["top_k"]) == (geom.n_routed_experts, geom.hidden,
                                                                 geom.num_experts_per_tok)
        assert ps.grid(row, m) == list(range(1, m + 1))
    # one router shape: the union over both files is one signature, at the larger step
    union = {k: m for k, m in ps.derive(geom, [gcfg.Deployment.load(DEPLOY / f"{n}.json")
                                               for n in ("rollout_1x4_bf16", "node4x8_gsm8k_bf16")]).items()
             if json.loads(k)["kind"] == "glm_router"}
    assert len(union) == 1
