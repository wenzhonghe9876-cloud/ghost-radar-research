"""Read-only dataset binding and smoke tests for the thesis branch."""
import argparse
import collections
import json
import os
from pathlib import Path


def bind(root):
    root = Path(root).resolve(strict=True)
    man = json.loads((root/'manifest.json').read_text())
    items = man['episodes']
    if not items or not man.get('complete') or len(items)!=man['expected_episodes']:
        raise ValueError('expected a complete manifest')
    seen, groups = set(), {}
    for e in items:
        if e['episode_id'] in seen or e['config_hash'] != man['config_hash']:
            raise ValueError('duplicate or mismatched episode')
        seen.add(e['episode_id'])
        if groups.setdefault(e['group_id'],e['split']) != e['split']:
            raise ValueError('group crosses splits')
        cursor = 0
        for shard in e['shards']:
            path = (root/shard['path']).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file() or shard['start']!=cursor:
                raise ValueError(path)
            cursor += shard['frames']
        if cursor != e['frames']:
            raise ValueError('incomplete episode')
    return dict(man,root=str(root))


def smoke(man):
    import torch
    from dataset_torch import UAVDataset, collate_uav
    from thesis114 import Traditional, CNNLSTM, Gate
    from evaluate import supervised_loss
    torch.manual_seed(113)
    ds = UAVDataset(man,split='train',window=16)
    try:
        batch = collate_uav([ds[0]])
    finally:
        ds.close()
    x = batch['inputs']
    base = Traditional()(x)
    cnn = CNNLSTM()
    pred = cnn(x)
    loss = supervised_loss(pred,batch['targets'])
    if not torch.isfinite(loss):
        raise ValueError('nonfinite loss')
    loss.backward()
    gate = Gate(cnn.eval())
    with torch.no_grad():
        assert gate(base,x,-1) is base
        mixed = gate(base,x,1)
        assert gate.calls == 1 and gate.limit == 46
        for y in (base,pred,mixed):
            for key in ('position','velocity','class_logits'):
                if not torch.isfinite(y[key]).all():
                    raise ValueError(key)
    print('smoke passed: traditional, cnn_lstm, fixed gate (untrained)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',default=os.getenv('RADAR_DATA'))
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if not args.data:
        parser.error('set RADAR_DATA or --data')
    m = bind(args.data)
    print(m['root'],m['config_hash'],collections.Counter(e['split'] for e in m['episodes']))
    if args.smoke:
        smoke(m)
