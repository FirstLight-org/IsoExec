"""PP must preserve the model's complete packed logprob rows through its tensor output."""

from types import SimpleNamespace

import numpy as np
import torch

from isoexec.integrations.full_distribution import decode_full_rows, pack_full_row
from isoexec.runtimes.sglang.patches import _relay_pp_full_logprobs


class _LogitsOutput:
    def __init__(self, next_token_logits=None, customized_info=None):
        self.next_token_logits = next_token_logits
        self.customized_info = customized_info


class _Scheduler:
    def _pp_prepare_tensor_dict(self, result, batch):
        return {"next_token_ids": result.next_token_ids}

    def _pp_prep_batch_result(self, batch, mb_metadata, pp_outputs):
        return SimpleNamespace(logits_output=None)


def test_pp2_carries_full_logprobs_without_changing_float32_bits():
    class Scheduler(_Scheduler):
        pass

    _relay_pp_full_logprobs(Scheduler, _LogitsOutput)
    expected = np.array([[0.0, -1.25, -2.5], [-0.25, -3.0, -4.5]], dtype="<f4")
    rows = [pack_full_row(row) for row in expected]
    batch = SimpleNamespace(reqs=[object(), object()])
    result = SimpleNamespace(next_token_ids=torch.tensor([1, 2]),
                             logits_output=_LogitsOutput(customized_info={"full_logprobs": rows}))

    tensors = Scheduler()._pp_prepare_tensor_dict(result, batch)
    assert tensors["isoexec_full_logprobs"].dtype == torch.uint8
    assert tensors["next_token_ids"].tolist() == [1, 2]
    received = Scheduler()._pp_prep_batch_result(
        batch, None, SimpleNamespace(tensors={name: tensor.clone() for name, tensor in tensors.items()})
    )
    actual_rows = received.logits_output.customized_info["full_logprobs"]
    assert actual_rows == rows
    assert np.array_equal(decode_full_rows(actual_rows).view(np.uint8), expected.view(np.uint8))


def test_pp_without_full_logprobs_keeps_the_existing_output():
    class Scheduler(_Scheduler):
        pass

    _relay_pp_full_logprobs(Scheduler, _LogitsOutput)
    batch = SimpleNamespace(reqs=[object()])
    result = SimpleNamespace(next_token_ids=torch.tensor([1]), logits_output=_LogitsOutput())
    tensors = Scheduler()._pp_prepare_tensor_dict(result, batch)
    assert set(tensors) == {"next_token_ids"}
    received = Scheduler()._pp_prep_batch_result(batch, None, SimpleNamespace(tensors=tensors))
    assert received.logits_output is None
