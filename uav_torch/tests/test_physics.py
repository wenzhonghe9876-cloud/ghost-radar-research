import copy
import unittest
from unittest.mock import patch
import torch
from config import Config
from dataset_torch import UAVDataset, collate_uav
from dataset_physics import PhysicsWindowDataset, collate_physics, past_prefix
from evaluate import build_model, supervised_loss
from physics_losses import (supervised_terms, geometry_term, wrap_period, motion_term,
                             observed_pairs, global_mean, weight_at)
from physics_runtime import PairForward, freeze_batchnorm
from scene_torch import Scene
from radar_torch import generate_chunk
from micro_doppler import prepare_micro_inputs

torch.set_num_threads(2)


def motion_fixture():
    old_p = torch.tensor([[[[10., 2., 1.], [30., 2., 1.]]]])
    old_v = torch.tensor([[[[2., 0., 0.], [4., 0., 0.]]]])
    now_p = (old_p + .05*old_v).flip(2)
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    points = torch.zeros(1, 2, 1, 2, 12)
    points[:, 0, ..., :3] = old_p; points[:, 1, ..., :3] = now_p
    old_labels = torch.zeros(1, 1, 2, 26); old_labels[..., 0] = 1
    old_labels[..., 1] = torch.tensor([10., 11.])
    labels = old_labels.flip(2)
    inputs = dict(point_cloud=points, point_mask=mask[:, None].expand(1, 2, 1, 2),
                  bs_mask=torch.ones(1, 2, 1, dtype=torch.bool), time=torch.tensor([[0., .05]]))
    current = dict(position=now_p.clone().requires_grad_(), velocity=old_v.flip(2).clone().requires_grad_(), mask=mask)
    previous = dict(position=old_p.clone().requires_grad_(), velocity=old_v.clone().requires_grad_(), mask=mask)
    batch = dict(inputs=inputs, targets=dict(labels=labels, label_mask=mask),
                 previous_targets=dict(labels=old_labels, label_mask=mask))
    return current, previous, batch


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config(range_bins=16, n_chirps=8, max_paths=3)
        cls.raw = generate_chunk(Scene('S0', config=cls.cfg, duration=1), 0, 4)
        cls.episode = dict(episode_id=0, group_id=0, split='train', tensors=cls.raw)

    def test_supervised_objective_unchanged(self):
        dataset = UAVDataset(memory=[self.episode], window=4, radar_config=self.cfg.to_dict())
        batch = collate_uav([dataset[0]])
        model = build_model('pg').eval(); pred = model(batch['inputs'])
        terms = supervised_terms(pred, batch['targets'])
        new = global_mean(terms['classification']) + global_mean(terms['position']) + .25*global_mean(terms['velocity'])
        torch.testing.assert_close(new, supervised_loss(pred, batch['targets']))

    def test_readonly_dataset_and_previous_labels(self):
        a = UAVDataset(memory=[self.episode], window=4, radar_config=self.cfg.to_dict())[0]
        b = PhysicsWindowDataset(memory=[self.episode], window=4, with_previous=True, radar_config=self.cfg.to_dict())[0]
        for section in ('inputs', 'targets'):
            for key in a[section]: torch.testing.assert_close(a[section][key], b[section][key])
        torch.testing.assert_close(b['previous_targets']['labels'], self.raw['labels'][-2])
        batch = collate_physics([b]); self.assertEqual(batch['previous_targets']['labels'].shape[0], 1)

    def test_geometry_noise_free_and_doppler_alias(self):
        mask = torch.ones(1, 1, 1, dtype=torch.bool)
        pos = torch.tensor([[[[3., 4., 0.]]]], requires_grad=True)
        vel = torch.tensor([[[[20., 0., 0.]]]], requires_grad=True)
        pc = torch.zeros(1, 1, 1, 1, 12)
        pc[..., 3] = 5; pc[..., 4] = torch.atan2(torch.tensor(4.), torch.tensor(3.))
        pc[..., 6] = -8  # true radial 12 differs by period 20
        pc[..., 8:12] = .1
        labels = torch.zeros(1, 1, 1, 26); labels[..., 0] = 1
        inputs = dict(point_cloud=pc, bs_positions=torch.zeros(1, 1, 1, 3),
                      radar_meta=torch.tensor([[[100., 10., 1., 1., 0.]]]))
        pred = dict(position=pos, velocity=vel, mask=mask)
        targets = dict(labels=labels, label_mask=mask)
        loss = global_mean(geometry_term(pred, inputs, targets)); self.assertLess(float(loss), 1e-9)
        loss.backward(); self.assertTrue(torch.isfinite(pos.grad).all()); self.assertTrue(torch.isfinite(vel.grad).all())
        torch.testing.assert_close(wrap_period(torch.tensor(2*torch.pi-.01), 2*torch.pi), torch.tensor(-.01), atol=1e-6, rtol=1e-6)

    def test_padding_no_singular_gradient_and_nonzero_guidance(self):
        data = PhysicsWindowDataset(memory=[self.episode], window=4, radar_config=self.cfg.to_dict())
        batch = collate_physics([data[0]])
        labels = batch['targets']['labels']
        pred = dict(position=(labels[..., 7:10]+.5).requires_grad_(),
                    velocity=(labels[..., 10:13]+.2).requires_grad_(), mask=batch['inputs']['point_mask'][:, -1])
        loss = global_mean(geometry_term(pred, batch['inputs'], batch['targets']))
        loss.backward(); self.assertTrue(torch.isfinite(pred['position'].grad).all())
        self.assertGreater(float(pred['position'].grad.abs().sum()), 0)
        pred['mask'] = torch.zeros_like(pred['mask']); pred['position'] = torch.zeros_like(pred['position'], requires_grad=True)
        pred['velocity'] = torch.zeros_like(pred['velocity'], requires_grad=True)
        zero = global_mean(geometry_term(pred, batch['inputs'], batch['targets']))
        zero.backward(); self.assertEqual(float(zero), 0.)
        self.assertTrue(torch.isfinite(pred['position'].grad).all())

    def test_motion_matches_shuffled_slots(self):
        current, previous, batch = motion_fixture()
        index, valid = observed_pairs(batch['inputs'])
        self.assertEqual(index.tolist(), [[[1, 0]]]); self.assertTrue(valid.all())
        numerator, count = motion_term(current, previous, batch)
        self.assertEqual(float(count), 12.)
        self.assertLess(float(numerator), 1e-9)
        numerator.backward(); self.assertTrue(torch.isfinite(previous['velocity'].grad).all())

    def test_motion_rejects_wrong_id_without_changing_association(self):
        current, previous, batch = motion_fixture()
        before = observed_pairs(batch['inputs'])
        batch['targets']['labels'][..., 1] += 100
        after = observed_pairs(batch['inputs'])
        torch.testing.assert_close(before[0], after[0])
        numerator, count = motion_term(current, previous, batch)
        self.assertEqual(float(count), 0.); numerator.backward()
        self.assertTrue(torch.isfinite(current['position'].grad).all())

    def test_previous_prefix_never_sees_current_frame(self):
        data = PhysicsWindowDataset(memory=[self.episode], window=4, with_previous=True, radar_config=self.cfg.to_dict())
        inputs = prepare_micro_inputs(collate_physics([data[0]])['inputs'])
        model = build_model('pg').train(); freeze_batchnorm(model)
        previous = model(past_prefix(inputs))['position'].detach()
        changed = {k: v.clone() for k, v in inputs.items()}
        changed['rd_data'][:, -1] += 100; changed['point_cloud'][:, -1] += 100
        result = model(past_prefix(changed))['position'].detach()
        torch.testing.assert_close(previous, result, rtol=0, atol=0)

    def test_two_prefix_backward_for_both_models(self):
        data = PhysicsWindowDataset(memory=[self.episode], window=4, with_previous=True, radar_config=self.cfg.to_dict())
        batch = collate_physics([data[0]]); batch['inputs'] = prepare_micro_inputs(batch['inputs'])
        for name in ('pg', 'cnn'):
            net = build_model(name).train(); freeze_batchnorm(net)
            current, previous = PairForward(net, True)(batch['inputs'])
            loss = supervised_loss(current, batch['targets']) + .01*global_mean(geometry_term(current, batch['inputs'], batch['targets']))
            loss += .01*global_mean(motion_term(current, previous, batch))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()), name)

    def test_warmup(self):
        self.assertEqual(weight_at(0, .1, 100), 0.)
        self.assertAlmostEqual(weight_at(50, .1, 100), .05)
        self.assertEqual(weight_at(300, .1, 100), .1)
        self.assertEqual(weight_at(0, .1, 0), .1)

    def test_unequal_rank_counts_gradient_formula(self):
        # Algebraic test of the actual reduction function; no claim of real DDP execution.
        grads = []
        for values in ([1.], [2., 3., 4.]):
            weight = torch.tensor(2., requires_grad=True)
            numerator = (weight * torch.tensor(values)).square().sum()
            with patch('physics_losses.dist.is_initialized', return_value=True), \
                 patch('physics_losses.dist.get_world_size', return_value=2), \
                 patch('physics_losses.dist.all_reduce', side_effect=lambda t: t.fill_(4.)):
                global_mean((numerator, torch.tensor(float(len(values))))).backward()
            grads.append(weight.grad)
        torch.testing.assert_close(torch.stack(grads).mean(), torch.tensor(30.))


if __name__ == '__main__': unittest.main()
