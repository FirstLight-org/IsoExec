"""Every BF16 input word through the packed merge and the frozen scalar CUDA program."""
import importlib.util
import os
from pathlib import Path

import pytest
import torch

from isoexec.ops.residual.mhc_sm100 import ops


def compare():
    raw = os.environ["ISOEXEC_MHC_SCALAR_REFERENCE_SO"]
    path = Path(raw)
    spec = importlib.util.spec_from_file_location("mhc_scalar." + path.stem, path)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    words = torch.arange(1 << 16, dtype=torch.int32, device="cuda").to(torch.int16)
    finite = words.view(torch.bfloat16)
    finite = finite[finite.isfinite()].contiguous()
    assert len(finite) == 65280
    hidden = 4096
    flat = torch.cat((finite, finite[:256])).view(16, hidden)
    streams = torch.stack([flat.roll(s, dims=-1) for s in (0,1,7,129)], dim=1)
    out = flat.roll(3, dims=-1).contiguous()
    post = torch.tensor([0.5,-0.125,-0.,0.03125], device="cuda").expand(16,-1).contiguous()
    comb = torch.tensor([0.,-0.,0.03125,-0.03125,0.0625,-0.0625,0.125,-0.125,
                         1e-35,-1e-40,0.1001,-0.1001,1e-40,1e-38,0.,-0.],
                        device="cuda").expand(16,-1).contiguous()
    want = prior.merge_forward(streams, out, post, comb, True)
    torch.cuda.synchronize()
    actual = ops.merge_forward(streams, out, post, comb.reshape(-1,4,4))
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.view(torch.int16), want.view(torch.int16), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("ISOEXEC_MHC_SCALAR_REFERENCE_SO"),
                    reason="requires a separate frozen scalar CUDA extension")
def test_finite_bf16_words_and_signed_zeros():
    compare()


if __name__ == "__main__":
    compare()
    print("All finite BF16 inputs and 262144 output words match the frozen scalar program")
