"""CPU: the kernels' compile-time constants are the schedule policy's output for GLM-5.3's shape."""
import re
from pathlib import Path

from isoexec.ops import schedule_policy as sp
from isoexec.ops.attention.glm_kpool_sm100 import schedule, spec
from isoexec.ops.attention.sparse_sm100 import dualrail

SRC = Path(spec.__file__).parent / "csrc"


def test_generated_schedule():
    g = schedule.generate()
    assert g["policy"] == sp.VERSION == "7.4"
    assert g["iscore"] == {"S": 32, "G": 1, "merge": "tree", "lanes": 8}
    assert g["idot"] == {"S": 128, "G": 1, "merge": "tree", "lanes": 1}
    assert g["qa"]["S"] == 256 and g["O"]["S"] == 512 and g["sc"] == {"S": 512, "G": 1, "merge": "tree", "lanes": 2}
    assert g["ol"] == {"S": 64, "G": None, "merge": "continued", "lanes": 1}
    assert g["pz"] == g["pk"] == {"S": 4, "G": 1, "merge": "tree", "lanes": 1}
    assert g["list_capacity"] == schedule.KCAP == 2112 == dualrail.MAX_LIST_SLOTS


def test_selector_source_runs_one_segment_of_32_heads_on_8_lanes():
    src = (SRC / "selector.cu").read_text()
    assert int(re.search(r"constexpr int HI = (\d+);", src).group(1)) == schedule.generate()["iscore"]["S"] == spec.H_IDX
    assert int(re.search(r"constexpr int DI = (\d+);", src).group(1)) == schedule.generate()["idot"]["S"]
    body = src[src.index("float tot[4][2];"):src.index("// lane (lr, lc): lr < 4 writes")]
    assert "float u = 0.f;" in body and body.count("u = u + (wv[mt]") == 2          # 2 m-tiles x 2 rows = 4 terms per lane
    assert [int(x) for x in re.findall(r"__shfl_xor_sync\(0xffffffffu, u, (\d+)\)", body)] == [4, 8, 16]
    assert "hs[" not in body and "half0" not in src.split("// 2. score")[1].split("// 3. top-k")[0].replace("(v1 of", "")


def test_no_program_tag_anywhere():
    pkg = Path(spec.__file__).parent
    for path in [*pkg.glob("*.py"), *SRC.glob("*")]:
        text = path.read_text().lower()
        assert "program_tag" not in text and "glm_attention_tagged" not in text, path
        assert "nonabs = 1" not in text, path


def test_digest_is_stable_and_shape_sensitive():
    assert schedule.digest() == schedule.digest()
    assert schedule.digest(topk=1024) != schedule.digest()
