"""Read-only comparison with the exact source revision used to build this patch."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
reference = json.loads((root/'physics_base_fingerprints.json').read_text())
changed = []
for name, expected in reference['files'].items():
    path = root/name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        changed.append(name)
if changed:
    print('Source differs from validated torch27-md-v1; review these files before training:')
    print('\n'.join(changed))
    raise SystemExit(1)
print('PASS: original source matches validated torch27-md-v1; patch does not overwrite it.')
