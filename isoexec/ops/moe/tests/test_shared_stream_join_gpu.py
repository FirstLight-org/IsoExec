"""The shared-expert side stream is joined to the main stream on every exit, an exception included."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


@pytest.mark.parametrize("raiser", ["routed", "shared"])
def test_side_stream_joined_when_a_branch_raises(raiser, monkeypatch):
    from isoexec.ops.moe import shared_stream

    monkeypatch.setenv("ISOEXEC_MOE_SHARED_STREAM", "1")
    x = torch.zeros(8, device="cuda")
    done = torch.cuda.Event()

    def shared():
        torch.cuda._sleep(200_000_000)  # long enough that an unjoined side stream is still running below
        done.record()
        if raiser == "shared":
            raise ValueError("shared")

    def routed():
        raise ValueError("routed")

    with torch.no_grad():
        assert shared_stream.enabled(x)
        with pytest.raises(ValueError, match=raiser):
            shared_stream.overlapped(x, shared, routed)
    torch.cuda.current_stream().synchronize()
    assert done.query(), "the main stream finished before the side stream's work: no join on the exception path"


def test_normal_path_still_overlaps_and_joins():
    from isoexec.ops.moe import shared_stream

    x = torch.ones(1024, device="cuda")
    with torch.no_grad():
        r, s = shared_stream.overlapped(x, lambda: x * 2, lambda: x + 1)
        torch.cuda.current_stream().synchronize()
    assert torch.equal(r, x + 1) and torch.equal(s, x * 2)
