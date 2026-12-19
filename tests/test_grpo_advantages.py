"""Regression tests for issue #162: GRPO advantage modes and default temperature."""

import torch

from ouroboros.train.grpo import GRPOConfig, group_advantages


def test_group_advantages_floor_and_mean_dampen_validity_only_groups():
    assert GRPOConfig().temperature == 0.5
    assert GRPOConfig().advantage_mode == "group_std_floor"

    val_only = torch.tensor([[0.1] * 8 + [0.0] * 8])
    correct = torch.tensor([[2.1] * 8 + [0.1] * 8])

    a_floor_val = group_advantages(val_only, mode="group_std_floor", std_floor=0.5)
    a_floor_cor = group_advantages(correct, mode="group_std_floor", std_floor=0.5)
    assert float(a_floor_val.abs().max()) <= 0.101
    assert float(a_floor_cor.abs().max()) >= 0.99

    a_mean_val = group_advantages(val_only, mode="group_mean")
    assert float(a_mean_val.abs().max()) <= 0.051
