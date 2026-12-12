"""Every shipped deployment declaration loads and passes build-time admission and planning on CPU."""
import json
from pathlib import Path

import pytest

from isoexec.models.glm5_3_flash import config as gcfg
from isoexec.models.glm5_3_flash import prebuilt_sweep as ps
from isoexec.models.glm5_3_flash import runtime
from isoexec.schema import Axis, Placement

DEPLOY = Path(gcfg.__file__).parent / "deploy"
FIXTURES = Path(__file__).parent / "fixtures"
CONFIGS = sorted(p.name for p in DEPLOY.glob("*.json"))


def _geometry(fp8: bool):
    config = json.loads((FIXTURES / "config.json").read_text())
    if not fp8:
        config.pop("quantization_config")
    return gcfg.geometry(config)


def _placement(side: str, declared) -> Placement:
    group, one = object(), Axis(1, 0, None)

    def axis(size):
        return Axis(size, 0, group) if size > 1 else one

    return Placement(tp=axis(declared.tp), ep=axis(declared.ep), dp=axis(declared.dp), pp=one,
                     etp=axis(declared.tp) if declared.ep == 1 else one, cp=one, side=side, leaves=8,
                     sp=declared.sequence_parallel)


def test_the_directory_holds_the_declarations():
    assert len(CONFIGS) >= 10 and "node3x8_gsm8k_bf16_sp.json" in CONFIGS


@pytest.mark.parametrize("name", CONFIGS)
def test_declaration_is_admitted_and_planned(name):
    dep = gcfg.Deployment.load(DEPLOY / name)
    geom = _geometry(dep.projection == "fp8_checkpoint")
    gcfg.admit(geom, dep)
    for side in ("engine", "trainer"):
        runtime.admit_placement(geom, dep, _placement(side, dep.side(side)), f"{name}:{side}")
    identity = gcfg.program_identity(geom, dep)
    assert identity["digest"]
    first = next(other for other in CONFIGS if gcfg.Deployment.load(DEPLOY / other).projection == dep.projection)
    assert identity == gcfg.program_identity(geom, gcfg.Deployment.load(DEPLOY / first))  # one program per projection
    assert ps.signatures(geom, dep)
