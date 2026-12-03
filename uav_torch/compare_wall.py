"""Combine same-window baseline reports into a reviewable CSV."""
import argparse
import csv
import json
from pathlib import Path

COLUMNS=('model','point_precision','point_recall','point_f1',
         'all_true_position_rmse_m','all_true_velocity_rmse_mps',
         'matched_true_point_position_rmse_m','matched_true_point_velocity_rmse_mps',
         'true_grid_f1','true_grid_iou','wall_clock_seconds','windows_per_second',
         'per_window_p50_ms','per_window_p95_ms','windows','split','window','stride')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports',nargs='+',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();rows=[json.loads(Path(path).read_text()) for path in a.reports]
    for key in ('split','window','stride','windows'):
        if len({row[key] for row in rows})!=1:
            raise ValueError(f'Cannot compare reports with different {key}')
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=COLUMNS);writer.writeheader()
        for row in rows:writer.writerow({k:row.get(k) for k in COLUMNS})
    print(out.resolve())


if __name__=='__main__':main()
