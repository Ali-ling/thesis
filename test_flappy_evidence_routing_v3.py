"""Unit tests for the routed residual action head."""

from __future__ import annotations

import unittest

import torch

from flappy_evidence_routing_v3 import RoutedResidualHead


class RoutedResidualHeadTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.base = torch.nn.Linear(6, 2)
        self.head = RoutedResidualHead(self.base, hidden_width=8)
        self.features = torch.randn(5, 6)

    def test_initial_task_route_matches_base_route(self) -> None:
        self.head.set_route("baseline")
        baseline_logits = self.head(self.features)
        self.head.set_route("task")
        task_logits = self.head(self.features)
        torch.testing.assert_close(task_logits, baseline_logits)

    def test_base_head_is_frozen(self) -> None:
        self.assertTrue(
            all(
                not parameter.requires_grad
                for parameter in self.head.base_head.parameters()
            )
        )
        self.assertTrue(
            all(
                parameter.requires_grad
                for parameter in self.head.adapter_parameters()
            )
        )

    def test_task_route_can_change_after_adapter_update(self) -> None:
        self.head.set_route("baseline")
        baseline_logits = self.head(self.features)
        optimizer = torch.optim.SGD(self.head.adapter_parameters(), lr=0.1)
        self.head.set_route("task")
        loss = self.head(self.features).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        task_logits = self.head(self.features)
        self.assertFalse(torch.allclose(task_logits, baseline_logits))
        self.head.set_route("baseline")
        torch.testing.assert_close(self.head(self.features), baseline_logits)


if __name__ == "__main__":
    unittest.main()
