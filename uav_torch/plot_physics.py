"""Line comparisons from REAL training_log.json files, no fabricated result curves."""
import argparse
import json
import math
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True, help='LABEL=run_directory, e.g. A=runs/A B=runs/B')
    p.add_argument('--out', required=True)
    p.add_argument('--weights', choices=['raw', 'ema'], default='ema')
    args = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data = []
    for item in args.runs:
        name, path = item.split('=', 1)
        path = Path(path)
        log = json.loads((path/'training_log.json').read_text())
        if not log: raise ValueError(f'Empty log: {path}')
        data.append((name, path, log))
    def finish_axis(ax):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if not any(math.isfinite(float(y)) for line in ax.lines for y in line.get_ydata()):
            ax.text(.5, .5, 'No valid samples', ha='center', va='center', transform=ax.transAxes)
        ax.grid(alpha=.25); ax.legend()
    metrics = [('all_true_position_rmse_m', 'All-true position RMSE (m)'),
               ('all_true_velocity_rmse_mps', 'All-true velocity RMSE (m/s)'),
               ('true_grid_iou', 'Per-station grid IoU'), ('point_recall', 'True-point recall'),
               ('matched_true_point_position_rmse_m', 'Correct-class position RMSE (m)'),
               ('mean_position_correction_m', 'Mean position correction (m)')]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    for ax, (key, title) in zip(axes.flat, metrics):
        for name, path, rows in data:
            xs = [row['total_epoch'] for row in rows]
            ys = [row[args.weights].get(key) for row in rows]
            initial_path = path/'initial_validation.json'
            if initial_path.exists():
                initial = json.loads(initial_path.read_text())
                xs = [xs[0]-1] + xs; ys = [initial.get(key)] + ys
            ax.plot(xs, [float('nan') if y is None else y for y in ys], marker='o', label=name)
        ax.set(title=title, xlabel='Total epoch (pretrain + fine-tune)')
        finish_axis(ax)
    fig.suptitle(f'Validation comparison ({args.weights}); identical budget required')
    fig.savefig(out/'metrics_lines.png', dpi=180); fig.savefig(out/'metrics_lines.pdf'); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    for name, _, rows in data:
        xs = [r['total_epoch'] for r in rows]
        for ax, term in zip(axes.flat[:3], ('geometry', 'motion', 'position')):
            ys = [r[args.weights]['loss_terms'][term]['mean'] for r in rows]
            ax.plot(xs, [float('nan') if y is None else y for y in ys], marker='o', label=name)
            ax.set_title(f'Validation {term} loss')
        axes.flat[3].plot(xs, [r['lambda_geo'] for r in rows], label=name+' geo')
        axes.flat[3].plot(xs, [r['lambda_motion'] for r in rows], '--', label=name+' motion')
        axes.flat[4].plot(xs, [r['grad_norm'] for r in rows], marker='o', label=name)
        axes.flat[5].plot(xs, [r['lr'] for r in rows], marker='o', label=name)
    axes.flat[3].set_title('Physics weights'); axes.flat[4].set_title('Pre-clipping total gradient norm')
    axes.flat[5].set_title('Learning rate')
    for ax in axes.flat: ax.set_xlabel('Total epoch'); finish_axis(ax)
    fig.savefig(out/'physics_lines.png', dpi=180); fig.savefig(out/'physics_lines.pdf'); plt.close(fig)


if __name__ == '__main__':
    main()
