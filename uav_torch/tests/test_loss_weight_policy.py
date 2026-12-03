"""Pure-Python checks for the epoch feedback and resume state."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loss_weight_policy import PositionWeightPolicy


BASE = {'all_true_position_rmse_m': 2.8, 'point_recall': .99, 'point_f1': .99}


class PositionWeightPolicyTests(unittest.TestCase):
    def test_feedback_next_epoch_and_resume(self):
        policy = PositionWeightPolicy('feedback', BASE)
        self.assertEqual(policy.weight, 1.)
        self.assertEqual(policy.advance(0, BASE), 'warm_start')
        self.assertEqual(policy.weight, 2.)
        restored = PositionWeightPolicy.from_state_dict(policy.state_dict())
        self.assertEqual(restored.state_dict(), policy.state_dict())
        self.assertEqual(restored.advance(1, BASE), 'position_stall')
        self.assertEqual(restored.weight, 2.5)

    def test_classification_guard_and_bounds(self):
        policy = PositionWeightPolicy('feedback', BASE)
        policy.advance(0, BASE)
        degraded = dict(BASE, point_f1=.98)
        self.assertEqual(policy.advance(1, degraded), 'classification_guard')
        self.assertEqual(policy.weight, 1.5)
        for epoch in range(2, 30):
            policy.advance(epoch, BASE)
        self.assertLessEqual(policy.weight, 4.)
        self.assertGreaterEqual(policy.weight, 1.)


if __name__ == '__main__':
    unittest.main()
