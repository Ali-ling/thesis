"""Unit tests for the v6 low-rank residual adapter."""

from __future__ import annotations

import unittest

import torch

from flappy_low_rank_evidence_v6 import LowRankResidualLinear


class LowRankResidualLinearTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)
        self.base = torch.nn.Linear(8, 6)
        self.layer = LowRankResidualLinear(self.base, rank=3)
        self.values = torch.randn(7, 8)

    def test_zero_initialized_adapter_preserves_base_output(self) -> None:
        self.layer.set_adapter_enabled(False)
        base_output = self.layer(self.values)
        self.layer.set_adapter_enabled(True)
        adapted_output = self.layer(self.values)
        torch.testing.assert_close(adapted_output, base_output)

    def test_only_adapter_parameters_train(self) -> None:
        self.assertTrue(
            all(not parameter.requires_grad for parameter in self.layer.base.parameters())
        )
        self.assertTrue(
            all(
                parameter.requires_grad
                for parameter in self.layer.adapter_parameters()
            )
        )

    def test_adapter_can_change_output_and_be_disabled(self) -> None:
        self.layer.set_adapter_enabled(False)
        base_output = self.layer(self.values)
        self.layer.set_adapter_enabled(True)
        optimizer = torch.optim.SGD(self.layer.adapter_parameters(), lr=0.1)
        loss = self.layer(self.values).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.allclose(self.layer(self.values), base_output))
        self.layer.set_adapter_enabled(False)
        torch.testing.assert_close(self.layer(self.values), base_output)


if __name__ == "__main__":
    unittest.main()
