"""Collect identical-window predictions and render six visualization families."""
import argparse
from pathlib import Path
import torch
from visualization_data import collect
from visualization_plots import render


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run',help='Read-only evaluation + bounded exports + all figures')
    run.add_argument('--manifest',required=True);run.add_argument('--cnn-checkpoint',required=True);run.add_argument('--pg-checkpoint',required=True)
    run.add_argument('--out',required=True);run.add_argument('--device',default='cpu');run.add_argument('--workers',type=int,default=0)
    run.add_argument('--split',choices=['train','val','test','calibration'],default='test');run.add_argument('--window',type=int,default=8)
    run.add_argument('--stride',type=int,default=8);run.add_argument('--batch-size',type=int,default=2);run.add_argument('--max-batches',type=int)
    run.add_argument('--episode',type=int);run.add_argument('--export-frames',type=int,default=128);run.add_argument('--allow-no-micro',action='store_true')
    plot=sub.add_parser('plot',help='Replot saved tensors without rerunning inference');plot.add_argument('--report',required=True)
    for parser in (run,plot):
        parser.add_argument('--cnn-log');parser.add_argument('--pg-log');parser.add_argument('--station',type=int,default=0)
        parser.add_argument('--frame-index',type=int,default=0);parser.add_argument('--tag',default='Evaluation')
    args=p.parse_args();torch.set_num_threads(2)
    if args.command=='run':
        if min(args.window,args.stride,args.batch_size,args.export_frames)<1:p.error('window, stride, batch-size, export-frames must be positive')
        if args.max_batches is not None and args.max_batches<1:p.error('max-batches must be positive')
        report=collect(args)
    else:report=Path(args.report)
    out=render(report,args.cnn_log,args.pg_log,args.station,args.frame_index,args.tag)
    print(f'Figures ready: {out.resolve()}/index.html')

if __name__=='__main__':main()
