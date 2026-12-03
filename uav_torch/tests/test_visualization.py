import unittest
import torch
from visualization_data import CurveAccumulator,metric_summary
from evaluate import Metrics


class VisualizationTests(unittest.TestCase):
    def test_conditional_error_histogram_and_overflow(self):
        # Two accepted true candidates, one missed true and one ghost false positive.
        logits=torch.tensor([[[[0.,10,0,0],[0,10.,0,0],[0,0,10.,0],[0,10.,0,0]]]])
        labels=torch.zeros(1,1,4,26);labels[...,0]=torch.tensor([1,1,1,2])
        pos=torch.tensor([[[[3.,4,0],[200,0,0],[9,0,0],[0,0,0]]]])
        pred=dict(class_logits=logits,position=pos,mask=torch.ones(1,1,4,dtype=torch.bool))
        targets=dict(labels=labels,label_mask=pred['mask'])
        acc=CurveAccumulator('cpu');acc.update(pred,targets)
        self.assertEqual(int(acc.positive.sum()),3);self.assertEqual(int(acc.negative.sum()),1)
        self.assertEqual(int(acc.errors.sum()),2);self.assertEqual(int(acc.errors[50]),1);self.assertEqual(int(acc.errors[-1]),1)
    def test_missing_support_is_not_zero_error(self):
        row=metric_summary(Metrics('cpu').values)
        self.assertIsNone(row['matched_true_point_position_rmse_m']);self.assertIsNone(row['ghost_false_accept_rate'])
    def test_ghost_false_accept_denominator(self):
        values=torch.zeros(24,dtype=torch.float64);cm=values[:16].reshape(4,4);cm[2,1]=2;cm[2,2]=8
        row=metric_summary(values);self.assertAlmostEqual(row['ghost_false_accept_rate'],.2)

if __name__=='__main__':unittest.main()
