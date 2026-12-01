"""Run on one allocated B200 with the production fused-glue extension."""
import pytest
import torch

from .test_training_boundaries_cpu import check_embedding, check_hyperhead

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_packed_order_duplicate_weight_grad():
    check_embedding("cuda")


def test_fused_hyperhead_matches_each_bit():
    check_hyperhead("cuda")
