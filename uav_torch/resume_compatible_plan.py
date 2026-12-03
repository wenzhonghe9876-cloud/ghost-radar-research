"""Migrate only a known upstream plan fingerprint, without changing data or splits."""
import argparse
import hashlib
import json
from pathlib import Path
from config import implementation_hash
from dataset_torch import atomic_json


def migrate(root):
    here=Path(__file__).resolve().parent;original=json.loads((here/'upstream_fingerprints.json').read_text())
    root=Path(root);path=root/'plan.json';plan=json.loads(path.read_text())
    current=implementation_hash()
    if plan['implementation_hash']==current:return False
    if plan['implementation_hash']!=original['implementation_hash']:
        raise ValueError('Unknown generator source version; refusing to change its fingerprint')
    # Only the Dataset adapter changed. Core synthesis and layout/split/RNG logic must be byte-identical.
    for name in ('config.py','scene_torch.py','radar_torch.py','tensor_utils.py','generate_torch.py'):
        if hashlib.sha256((here/name).read_bytes()).hexdigest()!=original['files'][name]:
            raise ValueError('Core generator modified: '+name)
    backup=root/'plan.before_torch27.json'
    if not backup.exists():atomic_json(backup,plan)
    plan['implementation_hash']=current
    atomic_json(path,plan)
    return True

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);args=p.parse_args()
    print('Compatible fingerprint migrated; frames/seeds/splits unchanged.' if migrate(args.out) else 'Already compatible.')
