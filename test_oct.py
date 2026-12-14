"""Small checks that need no dataset: python -m unittest -v test_oct.py"""
import unittest

import numpy as np
import torch

from oct import FAMILIES, SCRATCH, device_for, indices, model_for, preprocess, scores, setup, train_mode


class TestOct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = device_for('cpu', 2)

    def test_shapes(self):
        """Every model maps (2 images) -> (2, 4 logits) at both input sizes."""
        for family in (*SCRATCH, *FAMILIES):
            net = model_for(family).eval()
            for size in (28, 64):
                x = preprocess(torch.zeros(2, size, size, dtype=torch.uint8), family, [.5, .25], self.dev)
                self.assertEqual(tuple(x.shape), (2, 1 if family in SCRATCH else 3, size, size))
                with torch.inference_mode():
                    y = net(x)
                self.assertEqual(tuple(y.shape), (2, 4))
                self.assertTrue(torch.isfinite(y).all())

    def test_stages(self):
        """Frozen stage trains only the head; fine-tuning adds the last two backbone stages.
        Frozen BatchNorm layers stay in eval mode; those in unfrozen stages are in train mode."""
        for family in FAMILIES:
            net = model_for(family)
            frozen, parts = setup(net, family, 'frozen')
            head = net.fc if family == 'resnet18' else net.classifier
            self.assertEqual(sum(p.numel() for p in frozen), sum(p.numel() for p in head.parameters()))
            train_mode(net, parts)
            self.assertTrue(all(not m.training for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)))
            fine, parts = setup(net, family, 'finetune')
            self.assertGreater(sum(p.numel() for p in fine), len(frozen))
            train_mode(net, parts)
            bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
            self.assertTrue(any(m.training for m in bns) and any(not m.training for m in bns))
            for m in bns:   # a BatchNorm layer is in train mode exactly when its weights are trainable
                self.assertEqual(m.training, m.weight.requires_grad)

    def test_residual_pair(self):
        """plain_deep and residual have identical layers; only the shortcut changes the output."""
        plain, res = model_for('plain_deep').eval(), model_for('residual').eval()
        self.assertEqual(list(plain.state_dict()), list(res.state_dict()))
        self.assertEqual(sum(p.numel() for p in plain.parameters()), sum(p.numel() for p in res.parameters()))
        res.load_state_dict(plain.state_dict())
        x = torch.randn(2, 1, 64, 64)
        with torch.inference_mode():
            self.assertFalse(torch.allclose(plain(x), res(x)))
        convs = sum(isinstance(m, torch.nn.Conv2d) for m in plain.modules())
        self.assertEqual(convs, 12)

    def test_split_and_scores(self):
        y = np.repeat(np.arange(4), [40, 20, 15, 25])
        ix = indices(y, 40, 42)
        np.testing.assert_array_equal(ix, indices(y, 40, 42))
        self.assertEqual(len(np.unique(ix)), 40)
        np.testing.assert_array_equal(indices(y, 0, 42), np.arange(len(y)))
        self.assertEqual(scores([0, 1, 2, 3], [0, 1, 2, 3])['macro_f1'], 1.)
        self.assertEqual(scores([0, 1, 2, 3], [0, 1, 2, 0])['recall'], [1., 1., 1., 0.])


if __name__ == '__main__':
    unittest.main()
