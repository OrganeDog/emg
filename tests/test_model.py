import unittest

import torch

from wrist_transfer.losses import PrototypeMemory, coral_loss
from wrist_transfer.model import CSTransferNet


class ModelTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1)
        self.model = CSTransferNet(
            num_classes=6,
            embed_dim=24,
            feature_dim=32,
            heads=4,
            channel_layers=1,
            temporal_layers=1,
            cdan_dim=64,
        )

    def test_variable_channel_domains_and_backward(self) -> None:
        source = torch.randn(3, 8, 128)
        target = torch.randn(2, 4, 128)
        source_coords = torch.randn(8, 2)
        target_coords = torch.randn(4, 2)
        source_output = self.model(source, source_coords)
        target_output = self.model(target, target_coords)

        self.assertEqual(source_output.logits.shape, (3, 6))
        self.assertEqual(target_output.logits.shape, (2, 6))
        domain = self.model.domain_logits(
            source_output.features,
            source_output.logits,
            0.5,
        )
        loss = (
            source_output.logits.mean()
            + target_output.logits.mean()
            + domain.mean()
            + coral_loss(source_output.features, target_output.features)
        )
        loss.backward()
        self.assertIsNotNone(self.model.classifier.weight.grad)

    def test_prototype_memory(self) -> None:
        memory = PrototypeMemory(num_classes=3, feature_dim=4)
        features = torch.randn(6, 4)
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        memory.update(features, labels)
        loss = memory.alignment_loss(features, labels)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(memory.initialized.all())


if __name__ == "__main__":
    unittest.main()
