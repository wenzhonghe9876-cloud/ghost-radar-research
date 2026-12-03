"""Publication-style offline figures. Tensor -> CPU list conversion ONLY at plotting boundary."""
import csv
import json
import math
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import ListedColormap
from visualization_data import MODELS

NAMES={'traditional':'DBSCAN + EKF + Hungarian','cnn':'CNN + LSTM + micro-Doppler','pg':'Perception network (Ldet only)'}
COLORS={'traditional':'#2878B5','cnn':'#E69F00','pg':'#9B59B6'}
MARKERS={'traditional':'o','cnn':'s','pg':'^'}
METRICS=[('point_precision','Precision'),('point_recall','Recall'),('point_f1','F1'),
         ('matched_true_point_position_rmse_m','Conditional position RMSE (m)'),
         ('matched_true_point_velocity_rmse_mps','Conditional velocity RMSE (m/s)'),('true_grid_iou','True-grid IoU')]


def line(ax,x,y,name):
    values=[float('nan') if v is None else v for v in y]
    ax.plot(x,values,label=NAMES[name],color=COLORS[name],marker=MARKERS[name],markersize=4,linewidth=1.6)
    ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    if values and not any(math.isfinite(v) for v in values):
        ax.text(.02,.95-.08*MODELS.index(name),f'{name}: no valid values',transform=ax.transAxes,color=COLORS[name],fontsize=8,va='top')


def finish(fig,out,name,caption):
    fig.text(.5,.008,caption,ha='center',va='bottom',fontsize=8,color='#555555')
    fig.tight_layout(rect=(0,.065,1,.96))
    fig.savefig(out/f'{name}.png',dpi=180,facecolor='white')
    fig.savefig(out/f'{name}.pdf',facecolor='white');plt.close(fig)


def training(out,paths,tag):
    fig,axes=plt.subplots(2,2,figsize=(12,8));fields=[('mean_train_loss','Training loss'),('point_f1','Validation F1'),
        ('matched_true_point_position_rmse_m','Validation conditional position RMSE (m)'),('true_grid_iou','Validation true-grid IoU')]
    any_data=False;all_epochs=[];has_rmse=False
    for m,path in paths.items():
        if not path:continue
        rows=json.loads(Path(path).read_text(encoding='utf-8'));any_data|=bool(rows)
        all_epochs.extend(r['epoch']+1 for r in rows)
        has_rmse|=any(r.get('matched_true_point_position_rmse_m') is not None for r in rows)
        for ax,(key,title) in zip(axes.flat,fields):
            line(ax,[r['epoch']+1 for r in rows],[r.get(key) for r in rows],m);ax.set(xlabel='Epoch',ylabel=title,title=title)
    if not any_data:
        for ax in axes.flat:ax.text(.5,.5,'Training logs not supplied',ha='center',transform=ax.transAxes)
    else:
        axes[0,0].legend(fontsize=8)
        for ax in axes.flat:
            ax.set_xlim(min(all_epochs)-.2,max(all_epochs)+.2);ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if not has_rmse:axes[1,0].set_yticks([])
    axes[0,1].set_ylim(-.03,1.03);axes[1,1].set_ylim(-.03,1.03)
    fig.suptitle(f'Training and validation | {tag}')
    finish(fig,out,'01_training','Only recorded epochs are shown. Missing RMSE stays missing; validation loss was not logged.')


def confusion(report,out,tag):
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    classes=['Background','True UAV','Ghost','Clutter']
    for ax,m in zip(axes,MODELS):
        cm=torch.tensor(report['models'][m]['overall']['point_confusion']);den=cm.sum(1,keepdim=True)
        norm=cm.float()/den.clamp_min(1);ax.imshow(norm.tolist(),vmin=0,vmax=1,cmap='Blues')
        for i in range(4):
            for j in range(4):
                txt=f'{int(cm[i,j])}\n{float(norm[i,j]):.0%}' if den[i,0] else '0\nN/A'
                ax.text(j,i,txt,ha='center',va='center',fontsize=9,color='white' if norm[i,j]>.5 else 'black')
        ax.set(xticks=range(4),yticks=range(4),xticklabels=classes,yticklabels=classes,title=NAMES[m],xlabel='Predicted',ylabel='Actual')
    fig.suptitle(f'Observed-candidate confusion matrices | {tag}')
    finish(fig,out,'02_confusion','Row normalized; counts also shown. N/A = no support. Background grid cells are not point candidates.')


def comparisons(report,out,tag):
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        keys=[k for k,_ in METRICS]+['ghost_false_accept_rate','matched_true_point_count','observed_candidates']
        w=csv.writer(f);w.writerow(['model','axis','value','windows','layouts',*keys])
        for m in MODELS:
            row=report['models'][m];w.writerow([m,'overall','all',report['evaluation']['windows'],'',*[row['overall'].get(k) for k in keys]])
            for axis,groups in row['groups'].items():
                for value,g in groups.items():w.writerow([m,axis,value,g['windows'],g['layouts'],*[g['metrics'].get(k) for k in keys]])
    for axis,label in [('level','Scenario level (joint difficulty)'),('num_bs','Number of base stations'),('num_targets','Number of UAVs')]:
        values=sorted(report['models']['traditional']['groups'][axis],key=lambda x:int(x[1:]) if axis=='level' else int(x))
        xs=list(range(len(values))) if axis=='level' else [int(v) for v in values]
        fig,axes=plt.subplots(2,3,figsize=(15,8))
        for ax,(key,title) in zip(axes.flat,METRICS):
            for m in MODELS:
                line(ax,xs,[report['models'][m]['groups'][axis][v]['metrics'].get(key) for v in values],m)
            ax.set(xlabel=label,ylabel=title,title=title,xticks=xs,xticklabels=values)
            if 'rmse' not in key:ax.set_ylim(-.03,1.03)
        axes[0,0].legend(fontsize=7)
        fig.suptitle(f'Baseline comparison by {axis} | {tag}')
        suffix='Only one condition: points, no trend claim.' if len(values)==1 else 'Lines connect observed conditions only; no smoothing or extrapolation.'
        finish(fig,out,f'03_compare_{axis}',suffix+' These are descriptive groups, not isolated causal effects; support counts are in metrics.csv.')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for m in MODELS:
        data=report['models'][m]['curves'];pos=torch.tensor(data['positive_score_hist']);neg=torch.tensor(data['negative_score_hist'])
        tp=pos.flip(0).cumsum(0).flip(0);fp=neg.flip(0).cumsum(0).flip(0)
        if pos.sum()>0:
            recall=tp/pos.sum();precision=tp/(tp+fp).clamp_min(1)
            good=tp+fp>0;axes[0].plot(recall[good].tolist(),precision[good].tolist(),color=COLORS[m],label=NAMES[m])
        hist=torch.tensor(data['position_error_hist']);count=int(hist.sum())
        if count:
            cdf=hist[:-1].cumsum(0)/count
            axes[1].plot((torch.arange(1,1001)*.1).tolist(),cdf.tolist(),color=COLORS[m],label=f'{m}: n={count}, >=100m={int(hist[-1])}')
        else:axes[1].plot([],[],color=COLORS[m],label=f'{m}: no correctly classified true candidates')
    axes[0].set(xlabel='True-candidate recall',ylabel='True-candidate precision',xlim=(0,1),ylim=(0,1.03),title='Score-threshold PR curves')
    axes[1].set(xlabel='3D position error (m)',ylabel='Conditional cumulative fraction',ylim=(0,1.03),title='Position-error CDF (0.1 m bins)',xscale='log')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle(f'Continuous baseline comparisons | {tag}')
    finish(fig,out,'03_compare_pr_cdf','PR thresholds are descriptive, not test-set tuning. CDF is conditional on correct true classification; read alongside recall.')


def frame_plots(record,report,out,station,tag):
    x=record['inputs'];y=record['targets'];b=station
    if b<0 or b>=len(x['bs_mask']) or not x['bs_mask'][b]:raise ValueError('Invalid selected station')
    obs=x['point_cloud'][b];actual=y['labels'][b,:,0].long();valid=x['point_mask'][b]&y['label_mask'][b]
    truth=y['truth_state'][y['target_mask']];title=f"episode {record['episode_id']}, frame {record['frame_id']}, station {b}"
    fig,axes=plt.subplots(1,4,figsize=(18,5))
    axes[0].scatter(truth[:,0].tolist(),truth[:,1].tolist(),marker='*',s=95,color='#149E60',label='Physical truth')
    ghosts=valid&(actual==2);axes[0].scatter(obs[ghosts,0].tolist(),obs[ghosts,1].tolist(),marker='x',c='#D62728',s=25,label='Observed ghost')
    axes[0].set_title('Ground truth + observed ghosts')
    for ax,m in zip(axes[1:],MODELS):
        p=record['predictions'][m];guess=p['class_logits'][b].argmax(-1);mask=valid&p['mask'][b]
        tp=mask&(actual==1)&(guess==1);fp=mask&(actual!=1)&(guess==1);fn=mask&(actual==1)&(guess!=1)
        pos=p['position'][b];gt=y['labels'][b,:,7:10]
        ax.scatter(truth[:,0].tolist(),truth[:,1].tolist(),marker='*',s=70,facecolors='none',edgecolors='#555555',label='Physical truth')
        for select,c,mk,label in [(tp,'#149E60','o','Correct true'),(fp,'#D62728','x','False target')]:
            ax.scatter(pos[select,0].tolist(),pos[select,1].tolist(),color=c,marker=mk,s=30,label=label)
        ax.scatter(gt[fn,0].tolist(),gt[fn,1].tolist(),facecolors='none',edgecolors='#E69F00',s=65,label='Missed true candidate')
        ax.set_title(NAMES[m],fontsize=10)
    for ax in axes:
        ax.scatter(x['bs_positions'][:,0].tolist(),x['bs_positions'][:,1].tolist(),c='#2878B5',marker='^',s=50,label='Base station')
        ax.set(xlim=(-5,305),ylim=(-5,305),xlabel='x (m)',ylabel='y (m)',aspect='equal');ax.grid(alpha=.15);ax.legend(fontsize=6,loc='upper left')
    fig.suptitle(f'Localization and ghost suppression | {title} | {tag}')
    finish(fig,out,'04_localization','Single-station candidate view in the 300 m domain. Points outside the domain are clipped; missed physical detections are not all candidate false negatives.')
    # Exact same binary occupancy rule as evaluate.Metrics, station b.
    grid=y['grid_labels'][b]==1;G=grid.shape[0];fig,axes=plt.subplots(1,4,figsize=(16,5))
    axes[0].imshow(grid.tolist(),origin='lower',extent=(0,300,0,300),cmap='Greens',vmin=0,vmax=1);axes[0].set_title('True occupied cells')
    for ax,m in zip(axes[1:],MODELS):
        p=record['predictions'][m];xy=(p['position'][b,:,:2]/2).floor().long();inside=((xy>=0)&(xy<G)).all(-1)
        select=valid&p['mask'][b]&(p['class_logits'][b].argmax(-1)==1)&inside
        pred=torch.zeros_like(grid);pred[xy[select,1],xy[select,0]]=True
        code=torch.zeros_like(grid,dtype=torch.long);code[pred&grid]=1;code[pred&~grid]=2;code[~pred&grid]=3
        ax.imshow(code.tolist(),origin='lower',extent=(0,300,0,300),vmin=0,vmax=3,cmap=ListedColormap(['white','#149E60','#D62728','#E69F00']))
        iy,ix=code.nonzero(as_tuple=True)
        ax.scatter((ix*2+1).tolist(),(iy*2+1).tolist(),s=20,facecolors='none',edgecolors=[['white','#149E60','#D62728','#E69F00'][int(c)] for c in code[iy,ix]])
        ax.set_title(NAMES[m],fontsize=9)
    for ax in axes:ax.set(xlabel='x (m)',ylabel='y (m)')
    fig.suptitle(f'2 m occupancy-grid errors | {title} | {tag}')
    finish(fig,out,'04_grid','Green = true positive; red = false positive; orange = false negative. Outlined cells are enlarged for visibility; no interpolation.')
    fig,axes=plt.subplots(1,3,figsize=(15,5));rd=torch.complex(x['rd_data'][b,0],x['rd_data'][b,1]);db=20*torch.log10(rd.abs().clamp_min(1e-12)/rd.abs().max().clamp_min(1e-12))
    meta=x['radar_meta'];rd_image=axes[0].imshow(db.tolist(),origin='lower',aspect='auto',extent=(-float(meta[1]),float(meta[1]),0,float(meta[0])),vmin=-60,vmax=0,cmap='magma');axes[0].set(title='RD magnitude (dB relative to peak)',xlabel='Radial velocity (m/s)',ylabel='Range (m)');fig.colorbar(rd_image,ax=axes[0],label='Relative dB',fraction=.046,pad=.04)
    for ax,cls,label in zip(axes[1:],[1,2],['True UAV','Ghost']):
        ids=(valid&(actual==cls)&x['md_mask'][b]).nonzero().flatten()
        if len(ids):
            j=int(ids[obs[ids,7].argmax()]);spec=x['md_spectrum'][b,j];W=x['rd_data'].shape[-1];chirp=float(meta[2])
            md_image=ax.imshow(spec.tolist(),origin='lower',aspect='auto',extent=(0,W*chirp*1000,-.5/chirp/1000,.5/chirp/1000),vmin=0,vmax=1,cmap='magma')
            scores=', '.join(f"{m}={float(record['predictions'][m]['class_logits'][b,j].softmax(-1)[1]):.2f}" for m in MODELS)
            windows=1+(W-min(32,W))//max(1,min(32,W)//4)
            ax.set_title(f'{label}: slot {j}, {windows} STFT window(s)\nP(class=true): {scores}',fontsize=8)
            fig.colorbar(md_image,ax=ax,label='Normalized log power',fraction=.046,pad=.04)
        else:
            ax.text(.5,.5,f'No observable {label} MD sample',ha='center',transform=ax.transAxes);ax.set_title(label);ax.set_axis_off()
        ax.set(xlabel='Approximate within-CPI time (ms)',ylabel='Body-relative Doppler (kHz)')
    fig.suptitle(f'RD and micro-Doppler evidence | {title} | {tag}')
    finish(fig,out,'05_rd_micro','Normalized, resampled STFT from RD range gates; not calibrated power/RPM. Ghosts can inherit rotor signatures; truth labels select display examples only.')


def trajectories(records,out,tag):
    times=[r['time'] for r in records];K=int(records[0]['targets']['target_mask'].sum())
    fig=plt.figure(figsize=(16,6));ax=fig.add_subplot(121);ax3=fig.add_subplot(122,projection='3d')
    errors={m:[] for m in MODELS};recalls={m:[] for m in MODELS}
    for k in range(K):
        gt=torch.stack([r['targets']['truth_state'][k,:3] for r in records]);ax.plot(gt[:,0].tolist(),gt[:,1].tolist(),color='black',linestyle='--',label='Truth' if k==0 else None)
        ax3.plot(gt[:,0].tolist(),gt[:,1].tolist(),gt[:,2].tolist(),color='black',linestyle='--')
        for m in MODELS:
            points=[]
            for r in records:
                y=r['targets'];p=r['predictions'][m];valid=y['label_mask']&p['mask'];labels=y['labels']
                good=valid&(labels[...,0]==1)&(labels[...,1]==k)&(p['class_logits'].argmax(-1)==1)
                points.append(p['position'][good].mean(0) if good.any() else torch.full((3,),float('nan')))
            pos=torch.stack(points);ax.plot(pos[:,0].tolist(),pos[:,1].tolist(),color=COLORS[m],marker=MARKERS[m],markersize=3,label=NAMES[m] if k==0 else None)
            ax3.plot(pos[:,0].tolist(),pos[:,1].tolist(),pos[:,2].tolist(),color=COLORS[m],marker=MARKERS[m],markersize=3)
    for r in records:
        for m in MODELS:
            y=r['targets'];p=r['predictions'][m];true=y['label_mask']&p['mask']&(y['labels'][...,0]==1);good=true&(p['class_logits'].argmax(-1)==1)
            e=(p['position']-y['labels'][...,7:10]).square().sum(-1)
            errors[m].append(float(e[good].mean().sqrt()) if good.any() else None)
            recalls[m].append(float(good.sum()/true.sum()) if true.any() else None)
    ax.set(xlabel='x (m)',ylabel='y (m)',title='XY paths (truth-aligned diagnostics)');ax.legend(fontsize=7);ax.grid(alpha=.2)
    ax3.set(xlabel='x (m)',ylabel='y (m)',zlabel='z (m)',title='3D paths (truth-aligned diagnostics)')
    fig.suptitle(f'Episode {records[0]["episode_id"]}: exported time interval | {tag}')
    finish(fig,out,'06_trajectories','GT IDs group correctly classified direct-path candidates for diagnostics ONLY; cross-station mean, not estimated track IDs. Missing predictions break lines.')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for m in MODELS:line(axes[0],times,errors[m],m);line(axes[1],times,recalls[m],m)
    axes[0].set(xlabel='Time (s)',ylabel='Conditional point RMSE (m)',title='Position error over time');axes[1].set(xlabel='Time (s)',ylabel='True-candidate recall',ylim=(-.03,1.03),title='Detection continuity over time')
    axes[0].legend(fontsize=7);fig.suptitle(f'Time-series diagnostics | {tag}')
    finish(fig,out,'06_time_errors','Exported subset only; per-candidate errors before cross-station averaging. No true positives => missing RMSE, never zero.')


def render(report_path,cnn_log=None,pg_log=None,station=0,frame_index=0,tag='Evaluation'):
    report_path=Path(report_path);report=json.loads(report_path.read_text(encoding='utf-8'));out=report_path.parent/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    paths=report['export']['frames'];records=[]
    if not 0<=frame_index<len(paths):raise ValueError('frame-index outside exported frames')
    selected=None
    for i,path in enumerate(paths):
        full=torch.load(report_path.parent/path,map_location='cpu',weights_only=True)
        if i==frame_index:selected=full
        records.append(dict(episode_id=full['episode_id'],time=full['time'],
            targets={k:full['targets'][k] for k in ('labels','label_mask','truth_state','target_mask')},
            predictions={m:{k:full['predictions'][m][k] for k in ('position','class_logits','mask')} for m in MODELS}))
    training(out,{'cnn':cnn_log,'pg':pg_log},tag);confusion(report,out,tag);comparisons(report,out,tag)
    frame_plots(selected,report,out,station,tag);trajectories(records,out,tag)
    (out/'plot_selection.json').write_text(json.dumps(dict(station=station,frame_index=frame_index,episode_id=selected['episode_id'],frame_id=selected['frame_id'],tag=tag),indent=2),encoding='utf-8')
    images=sorted(out.glob('*.png'));cards='\n'.join(f'<section><h2>{p.stem}</h2><a href="{p.stem}.pdf">PDF</a><img src="{p.name}" alt="{p.stem}"></section>' for p in images)
    import html
    notice='; '.join(report['warnings']) or 'Same evaluation windows for all three models.'
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>UAV baseline figures</title><style>body{font:16px sans-serif;max-width:1400px;margin:30px auto;background:#f5f7fa}section{background:white;padding:20px;margin:20px 0}img{width:100%}h2{font-size:18px}</style><h1>'+html.escape(tag)+'</h1><p>'+html.escape(notice)+'</p><p>Evaluation windows: '+str(report['evaluation']['windows'])+'; exported frames: '+str(len(records))+'. Training smoke results are not performance claims.</p>'+cards,encoding='utf-8')
    return out
