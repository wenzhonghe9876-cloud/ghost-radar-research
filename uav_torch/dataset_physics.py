"""Read-only extension: original shards, splits, tensor inputs and labels stay intact."""
from bisect import bisect_right
import torch
from torch.utils.data import DataLoader
from dataset_torch import UAVDataset, collate_uav, _pad


class PhysicsWindowDataset(UAVDataset):
    def __init__(self, *args, with_previous=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.with_previous = with_previous
        if with_previous and self.window < 2:
            raise ValueError('Motion loss requires window >= 2')

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if self.with_previous:
            if index < 0:
                index += len(self)
            e = bisect_right(self.ends, index)
            before = self.ends[e - 1] if e else 0
            end = (index - before) * self.stride + self.window
            previous = self._frames(self.episodes[e], end - 2, end - 1,
                                    ('labels', 'label_mask'))
            sample['previous_targets'] = {k: v[0] for k, v in previous.items()}
        return sample


def collate_physics(samples):
    batch = collate_uav(samples)
    if 'previous_targets' in samples[0]:
        b, p = batch['targets']['labels'].shape[1:3]
        batch['previous_targets'] = {}
        for key in ('labels', 'label_mask'):
            values = []
            for sample in samples:
                value = sample['previous_targets'][key]
                values.append(_pad(value, (b, p, *value.shape[2:])))
            batch['previous_targets'][key] = torch.stack(values)
    return batch


def physics_loader(dataset, batch_size=4, workers=0, sampler=None,
                   shuffle=False, pin_memory=False, seed=42):
    if dataset.memory and dataset.episodes and dataset.episodes[0]['tensors']['rd_data'].is_cuda:
        if workers:
            raise ValueError('GPU memory Dataset requires workers=0')
        pin_memory = False
    options = dict(dataset=dataset, batch_size=batch_size,
                   shuffle=shuffle if sampler is None else False, sampler=sampler,
                   num_workers=workers, collate_fn=collate_physics,
                   pin_memory=pin_memory, generator=torch.Generator().manual_seed(seed))
    if workers:
        options.update(multiprocessing_context='spawn', persistent_workers=True,
                       prefetch_factor=2)
    return DataLoader(**options)


def past_prefix(inputs):
    """All current input fields have [N,T,...]; recompute CNN alignment on this prefix."""
    t = inputs['time'].shape[1]
    if t < 2:
        raise ValueError('No previous prefix')
    if any(v.shape[1] != t for v in inputs.values()):
        raise ValueError('Unexpected input field without a temporal dimension')
    return {k: v[:, :-1] for k, v in inputs.items()}
