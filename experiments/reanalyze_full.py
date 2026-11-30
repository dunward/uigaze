"""Offline full-data v2 evaluation; never imports the model API client.

Released-target metrics, corrected baselines, full reconstruction checks, and
human A -> B versus model -> the same B (CC and both partial correlations).
One checkpoint per image permits safe continuation of a long local analysis.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
import zlib

import numpy as np
import pandas as pd
from PIL import Image
import scipy

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data_loader import load_dataset, sample_pilot
from src.saliency.generator import generate_saliency_map, PROTOCOL_VERSION
from src.saliency.ueyes import load_fixation_index, image_fixations, duration_fixations, human_map
from src.metrics.evaluator import compute_auc, evaluate_all, compute_cc_partial
from experiments.baselines import load_map, load_fixmap, resize_map, CANONICAL, center_gaussian

METRICS=['CC','SIM','KL','NSS','AUC','CC_partial_global','CC_partial_category']
PRIMARY=['CC','CC_partial_global','CC_partial_category']
DURATIONS=['1s','3s','7s']
N_SPLITS=5
_PRIORS={}
_LOGS={}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def centered_unit(arr):
    a=arr.ravel().astype(np.float64)
    a-=a.mean()
    norm=np.linalg.norm(a)
    return (a/norm if norm else a),float(norm)


def partial(rpg,rpc,rgc):
    den=np.sqrt(max(0.,(1-rpc*rpc)*(1-rgc*rgc)))
    return float((rpg-rpc*rgc)/den) if den>1e-15 else 0.


class Prediction:
    def __init__(self,arr):
        self.arr=arr
        p=arr.astype(np.float64)
        # All model maps are saved uint8 levels; divide before density metrics
        # to retain the evaluator's [0,1] epsilon convention.
        if arr.dtype==np.uint8:p/=255.
        self.unit,self.norm=centered_unit(p)
        self.prob=p/(p.sum()+1e-10)
        self.logprob=np.log(self.prob+1e-10)


class Target:
    def __init__(self,gt,fix,priors):
        self.shape=gt.shape
        self.gt=gt
        self.fix=fix.astype(bool)
        self.valid_fix=bool(self.fix.any() and not self.fix.all())
        self.unit,self.norm=centered_unit(gt)
        self.prob=gt/(gt.sum()+1e-10)
        self.epsprob=self.prob+1e-10
        self.entropy_term=float(np.sum(self.epsprob*np.log(self.epsprob)))
        self.priors={k:centered_unit(v)[0] for k,v in priors.items()}
        self.rgc={k:float(np.dot(self.unit,v)) for k,v in self.priors.items()}

    def evaluate(self,p):
        cc=float(np.dot(p.unit,self.unit))
        row=dict(CC=cc,SIM=float(np.minimum(p.prob,self.prob).sum()),
                 KL=float(self.entropy_term-np.sum(self.epsprob*p.logprob)),
                 NSS=float(p.unit[self.fix.ravel()].mean()*np.sqrt(p.unit.size)) if self.valid_fix else None,
                 AUC=compute_auc(p.arr,self.fix) if self.valid_fix else None)
        rpc={k:float(np.dot(p.unit,c)) for k,c in self.priors.items()}
        for k in self.priors:row[f'CC_partial_{k}']=partial(cc,rpc[k],self.rgc[k])
        if not all(x is None or np.isfinite(x) for x in row.values()):raise ValueError('Nonfinite metric')
        return row,rpc


def init_worker(index_path):
    global _PRIORS,_LOGS
    for d in DURATIONS:
        with np.load(ROOT/f'results/full/baselines/{d}/gt_priors.npz') as z:
            _PRIORS[d]={k:z[k] for k in z.files}
    index=pd.read_pickle(index_path)
    _LOGS={name:g for name,g in index.groupby('MEDIA_NAME',sort=False)}


def priors_for(gt,category,duration):
    p=_PRIORS[duration];canon=resize_map(gt,*CANONICAL);h,w=gt.shape
    priors={}
    for name,sumkey,nkey in [('global','sum_global','n_total'),('category',f'sum_{category}',f'n_{category}')]:
        loo=(p[sumkey]-canon)/(int(p[nkey])-1)
        priors[name]=resize_map(loo/loo.max(),h,w)
    return priors


def one_image(task):
    iid,category,name,models,out=task
    checkpoint=Path(out)/'checkpoints'/f'{iid}.json.gz'
    targets={};base_rows=[];model_rows=[];human_rows=[];matched_rows=[];validation=[];excluded=[]
    for duration in DURATIONS:
        gt=load_map(ROOT/f'data/saliency_maps/heatmaps_{duration}'/name)
        fix=load_fixmap(ROOT/f'data/saliency_maps/fixmaps_{duration}'/name)
        if gt.shape!=fix.shape:raise ValueError((iid,duration,'fixmap shape mismatch'))
        if not fix.any() or fix.all():
            excluded.append(dict(image_id=iid,duration=duration,
                reason='released fixation map has no positive or no negative pixels; NSS/AUC unavailable'))
        h,w=gt.shape
        priors=priors_for(gt,category,duration)
        target=Target(gt,fix,priors);targets[duration]=target
        baselines={'uniform':np.full((h,w),.5),
                   'noise':np.random.default_rng(int(hashlib.md5(iid.encode()).hexdigest()[:8],16)).random((h,w)),
                   'mean_gt':priors['global'],'mean_gt_cat':priors['category']}
        for frac in [.15,.25,.35]:baselines[f'center_g{int(frac*100)}']=center_gaussian(h,w,frac*min(h,w))
        for label,arr in baselines.items():
            metrics,_=target.evaluate(Prediction(arr))
            # A prior conditioned on itself has no defined residual correlation.
            for m in PRIMARY[1:]:metrics.pop(m)
            base_rows.append(dict(image_id=iid,category=category,duration=duration,baseline=label,**metrics))
        del baselines,priors,gt,fix
    assert len({t.shape for t in targets.values()})==1,(iid,'duration map dimensions differ')
    cached=[]
    for model in models:
        for run in [1,2,3]:
            path=ROOT/f'results/full/predictions/{model}/{iid}_run{run:02d}.json'
            if not path.exists():
                excluded.append(dict(image_id=iid,model=model,run=run,reason='missing prediction'));continue
            points=[SimpleNamespace(**p) for p in json.loads(path.read_text())]
            if not points:
                excluded.append(dict(image_id=iid,model=model,run=run,reason='empty prediction'));continue
            arr=generate_saliency_map(points,w,h,backend='sparse')
            q=np.rint(arr*255).astype(np.uint8)
            p=Prediction(q);rpcs={}
            for duration,target in targets.items():
                metrics,rpcs[duration]=target.evaluate(p)
                model_rows.append(dict(image_id=iid,category=category,model=model,run=run,
                                       duration=duration,n_points=len(points),**metrics))
            # Retain only the small uint8 maps and scalar moments for common-
            # target correlations. No model output is requested again.
            cached.append(dict(model=model,run=run,q=q,mean_q=float(q.mean()),norm_q=p.norm*255.,rpc=rpcs))
            del arr,p
    if name not in _LOGS:raise ValueError((iid,'No human logs'))
    g=image_fixations(_LOGS[name],w,h)
    participants=sorted(g.participant.unique())
    if len(participants)<4:excluded.append(dict(image_id=iid,reason='fewer than four valid participants'))
    rng=np.random.default_rng(42+zlib.crc32(iid.encode())%10000)
    # Reuse the same participant assignments across cumulative durations.
    splits=[set(rng.permutation(participants)[:len(participants)//2]) for _ in range(N_SPLITS)]
    for duration,target in targets.items():
        gd=duration_fixations(g,duration)
        full=human_map(gd,w,h,backend='sparse')
        full_unit,_=centered_unit(full)
        validation.append(dict(image_id=iid,category=category,duration=duration,n_rows=len(gd),
                               n_participants=gd.participant.nunique(),CC=float(np.dot(full_unit,target.unit)),
                               mean_abs_error=float(np.mean(abs(full-target.gt)))))
        del full,full_unit
        if len(participants)<4:continue
        for split,half_a in enumerate(splits):
            ga,gb=gd[gd.participant.isin(half_a)],gd[~gd.participant.isin(half_a)]
            if ga.empty or gb.empty or ga.FPOGD.sum()<=0 or gb.FPOGD.sum()<=0:
                excluded.append(dict(image_id=iid,duration=duration,split=split,reason='empty or zero-duration human half'));continue
            a=human_map(ga,w,h,backend='sparse');b=human_map(gb,w,h,backend='sparse')
            au,_=centered_unit(a);bu,_=centered_unit(b)
            cc=float(np.dot(au,bu))
            bc={k:float(np.dot(bu,c)) for k,c in target.priors.items()}
            ac={k:float(np.dot(au,c)) for k,c in target.priors.items()}
            primary=dict(CC=cc,**{f'CC_partial_{k}':partial(cc,ac[k],bc[k]) for k in bc})
            ap=a/(a.sum()+1e-10);bp=b/(b.sum()+1e-10)
            human_rows.append(dict(image_id=iid,category=category,duration=duration,split=split,
                n_a=ga.participant.nunique(),n_b=gb.participant.nunique(),n_rows_a=len(ga),n_rows_b=len(gb),
                SIM=float(np.minimum(ap,bp).sum()),KL=float(np.sum((bp+1e-10)*np.log((bp+1e-10)/(ap+1e-10)))),**primary))
            matched_rows.append(dict(image_id=iid,category=category,duration=duration,split=split,
                                     model='human_A',n_runs=1,**primary))
            by_model={}
            b_sum=float(bu.sum())
            for c in cached:
                # bu sums to zero; explicitly subtract its tiny numerical mean
                # contribution so this remains centered even on huge canvases.
                q=c['q'].ravel()
                numerator=np.einsum('i,i->',q,bu,optimize=False)-c['mean_q']*b_sum
                r=float(numerator/c['norm_q']) if c['norm_q'] else 0.
                row=dict(CC=r,**{f'CC_partial_{k}':partial(r,c['rpc'][duration][k],bc[k]) for k in bc})
                by_model.setdefault(c['model'],[]).append(row)
            for model,rows in by_model.items():
                matched_rows.append(dict(image_id=iid,category=category,duration=duration,split=split,
                    model=model,n_runs=len(rows),**{m:float(np.mean([r[m] for r in rows])) for m in PRIMARY}))
            del a,b,au,bu,ap,bp
    result=dict(image_id=iid,models=model_rows,baselines=base_rows,human=human_rows,
                matched=matched_rows,reconstruction=validation,excluded=excluded)
    temporary=checkpoint.with_suffix('.tmp')
    with gzip.open(temporary,'wt') as f:json.dump(result,f,allow_nan=False)
    temporary.replace(checkpoint)
    return iid,len(model_rows),len(matched_rows)


def prepare(out,samples,models):
    out.mkdir(parents=True,exist_ok=True);(out/'checkpoints').mkdir(exist_ok=True)
    input_paths=sorted((ROOT/'data/eyetracker_logs').glob('*_fixations.csv'))+[ROOT/'data/image_types.csv']
    for duration in DURATIONS:input_paths.append(ROOT/f'results/full/baselines/{duration}/gt_priors.npz')
    missing=[]
    for s in samples:
        for d in DURATIONS:
            input_paths.extend([ROOT/f'data/saliency_maps/heatmaps_{d}'/s.image_path.name,
                                ROOT/f'data/saliency_maps/fixmaps_{d}'/s.image_path.name])
        for model in models:
            for run in [1,2,3]:
                p=ROOT/f'results/full/predictions/{model}/{s.image_id}_run{run:02d}.json'
                if p.exists():input_paths.append(p)
                else:missing.append(dict(image_id=s.image_id,model=model,run=run))
    source_names=['src/saliency/generator.py','src/saliency/ueyes.py','src/metrics/evaluator.py',
                  'experiments/reanalyze_full.py','experiments/baselines.py','src/data_loader.py']
    config=dict(protocol=PROTOCOL_VERSION,n_images=len(samples),models=models,durations=DURATIONS,
        n_runs=3,n_splits=N_SPLITS,seed=42,auc='Exact ROC rank AUC; nonfixated-pixel negatives; half credit for ties',
        maps='Display sigma 40 -> original image pixels; weighted splats; UEyes x/y filtering; uint8 truncation; no JPEG re-encoding',
        model_pixels='floor(x*width), floor(y*height); valid normalized endpoint 1 maps to final pixel',
        human_pixels='BPOG valid rows, strict in-image bounds, integer placement; FPOGD weights',
        time='TIME<=1, TIME<=3, whole trial for released 7s; same five participant splits across durations',
        priors='Duration-specific LOO global and category priors from existing released-map caches',
        paired_human='Human A and models evaluated against the same reconstructed B; CC and both partial correlations',
        backend='Sparse exact separable Gaussian, checked against scipy.ndimage.gaussian_filter',
        source_sha256={n:sha(ROOT/n) for n in source_names},
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in input_paths},
        missing_predictions=missing,
        software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__))
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        for key in ['protocol','source_sha256','input_sha256','n_splits','models']:
            if previous[key]!=config[key]:raise ValueError(f'Resume inputs/protocol changed: {key}; use another output folder')
    else:manifest_path.write_text(json.dumps(config,indent=2)+'\n')
    index_path=out/'human_fixations_v2.pkl'
    if not index_path.exists():load_fixation_index(ROOT/'data/eyetracker_logs').to_pickle(index_path)
    pd.DataFrame(missing,columns=['image_id','model','run']).to_csv(out/'missing_predictions.csv',index=False)
    return index_path


def summarize(out,samples,models,n_boot=10000):
    collected={k:[] for k in ['models','baselines','human','matched','reconstruction','excluded']}
    for s in samples:
        with gzip.open(out/'checkpoints'/f'{s.image_id}.json.gz','rt') as f:d=json.load(f)
        for key in collected:collected[key].extend(d[key])
    frames={k:pd.DataFrame(rows) for k,rows in collected.items()}
    for key,df in frames.items():df.to_csv(out/f'{key}_raw.csv',index=False)
    df=frames['models']
    assert not df.duplicated(['image_id','model','run','duration']).any()
    expected=sum((ROOT/f'results/full/predictions/{m}/{s.image_id}_run{r:02d}.json').exists()
                 for m in models for s in samples for r in [1,2,3])*3
    assert len(df)==expected,(len(df),expected)
    for m in METRICS:
        if m not in ['NSS','AUC']:assert df[m].notna().all(),m
        assert np.isfinite(df[m].dropna()).all(),m
    by_image=df.groupby(['duration','model','image_id','category'])[METRICS].mean().reset_index()
    counts=df.groupby(['duration','model','image_id']).run.nunique().rename('n_runs').reset_index()
    by_image=by_image.merge(counts,on=['duration','model','image_id'],validate='one_to_one')
    by_image.to_csv(out/'model_per_image.csv',index=False)
    complete=by_image[by_image.n_runs==3]
    complete.groupby(['duration','model'])[METRICS].agg(['mean','std','count']).to_csv(out/'summary_available.csv')
    complete.groupby(['duration','model','category'])[METRICS].mean().to_csv(out/'summary_by_category_available.csv')
    eligible=complete[complete.duration=='7s'].groupby('image_id').model.nunique()
    ids=sorted(eligible[eligible==len(models)].index)
    metadata=pd.DataFrame([dict(image_id=s.image_id,category=s.category) for s in samples]).set_index('image_id').loc[ids]
    metadata.reset_index().to_csv(out/'matched_images.csv',index=False)
    weight_cache={}
    def stats(v,selected_ids=None):
        selected_ids=ids if selected_ids is None else selected_ids
        v=np.asarray(v,float);valid=np.isfinite(v)
        if not valid.any():return dict(mean=np.nan,ci_low=np.nan,ci_high=np.nan,n=0)
        cats=metadata.loc[selected_ids,'category'].to_numpy()[valid]
        key=tuple(cats)
        if key not in weight_cache:
            rng=np.random.default_rng(42)
            ix=np.concatenate([rng.choice(np.flatnonzero(cats==c),size=(n_boot,int((cats==c).sum())))
                               for c in sorted(set(cats))],axis=1)
            weights=np.zeros((n_boot,len(cats)),dtype=np.float64)
            for i,row in enumerate(ix):weights[i]=np.bincount(row,minlength=len(cats))/len(cats)
            weight_cache[key]=weights
        boot=weight_cache[key]@v[valid];lo,hi=np.quantile(boot,[.025,.975])
        return dict(mean=float(v[valid].mean()),ci_low=float(lo),ci_high=float(hi),n=int(valid.sum()))
    human_counts=frames['matched'][frames['matched'].model=='human_A'].groupby(['image_id','duration']).split.nunique()
    all_durations=human_counts[human_counts==N_SPLITS].reset_index().groupby('image_id').duration.nunique()
    human_ids=sorted(set(ids)&set(all_durations[all_durations==len(DURATIONS)].index))
    if not human_ids:raise ValueError('No complete paired human/model images')
    metadata.loc[human_ids].reset_index().to_csv(out/'matched_human_images.csv',index=False)
    excluded_human=[]
    for s in samples:
        if s.image_id not in human_ids:
            excluded_human.append(dict(image_id=s.image_id,category=s.category,
                reason='incomplete three-run model set' if s.image_id not in ids
                       else 'fewer than four valid participants or an empty/zero-duration half in at least one of five splits/durations'))
    pd.DataFrame(excluded_human).to_csv(out/'human_comparison_exclusions.csv',index=False)
    human_cats=metadata.loc[human_ids,'category'].to_numpy()
    main=[];differences=[];human_comparisons=[];split_stats=[]
    for duration in DURATIONS:
        prior={name:g.set_index('image_id').loc[ids] for name,g in frames['baselines'][frames['baselines'].duration==duration].groupby('baseline')}
        for name,g in prior.items():
            for m in METRICS[:5]:main.append(dict(duration=duration,method=name,metric=m,**stats(g[m])))
        for model in models:
            g=complete[(complete.duration==duration)&(complete.model==model)].set_index('image_id').loc[ids]
            for m in METRICS:
                main.append(dict(duration=duration,method=model,metric=m,**stats(g[m])))
                if m in METRICS[:5]:
                    for label in ['mean_gt','mean_gt_cat']:
                        differences.append(dict(duration=duration,model=model,baseline=label,metric=m,**stats(g[m]-prior[label][m])))
        # Keep all five paired participant splits, then resample images and
        # choose one split independently for each sampled image occurrence.
        hm=frames['matched']
        hm=hm[(hm.duration==duration)&hm.image_id.isin(human_ids)&((hm.n_runs==3)|(hm.model=='human_A'))]
        human=hm[hm.model=='human_A'].set_index(['image_id','split'])
        for model,g in hm.groupby('model'):
            a=g.set_index(['image_id','split'])
            wanted=pd.MultiIndex.from_product([human_ids,range(N_SPLITS)],names=['image_id','split'])
            if not wanted.isin(a.index).all():raise ValueError('Missing human split; explicit paired exclusion required')
            a=a.loc[wanted];b=human.loc[wanted]
            for metric in PRIMARY:
                matrix=a[metric].to_numpy().reshape(len(human_ids),N_SPLITS)
                human_matrix=b[metric].to_numpy().reshape(len(human_ids),N_SPLITS)
                split_stats.append(dict(duration=duration,model=model,metric=metric,
                    mean_within_image_split_sd=float(matrix.std(axis=1,ddof=1).mean()),
                    **stats(matrix.mean(axis=1),human_ids)))
                # Nested resampling is generated in bounded batches and paired
                # with the same human B for each image/split draw.
                nested_rng=np.random.default_rng(4242)
                boot=[];boot_delta=[]
                for start in range(0,n_boot,250):
                    size=min(250,n_boot-start)
                    ix=np.concatenate([nested_rng.choice(np.flatnonzero(human_cats==c),size=(size,int((human_cats==c).sum())))
                                       for c in sorted(set(human_cats))],axis=1)
                    si=nested_rng.integers(N_SPLITS,size=ix.shape)
                    boot.extend(matrix[ix,si].mean(axis=1))
                    boot_delta.extend((matrix-human_matrix)[ix,si].mean(axis=1))
                lo,hi=np.quantile(boot,[.025,.975]);dl,dh=np.quantile(boot_delta,[.025,.975])
                human_comparisons.append(dict(duration=duration,model=model,metric=metric,n=len(human_ids),
                    mean=float(matrix.mean()),ci_low=float(lo),ci_high=float(hi),
                    mean_minus_human=float((matrix-human_matrix).mean()),delta_ci_low=float(dl),delta_ci_high=float(dh)))
    pd.DataFrame(main).to_csv(out/'summary_matched_ci.csv',index=False)
    pd.DataFrame(differences).to_csv(out/'paired_model_minus_prior.csv',index=False)
    pd.DataFrame(human_comparisons).to_csv(out/'matched_human_comparison_ci.csv',index=False)
    pd.DataFrame(split_stats).to_csv(out/'participant_split_uncertainty.csv',index=False)
    frames['reconstruction'].groupby('duration')[['CC','mean_abs_error']].agg(['mean','min','median','count']).to_csv(out/'reconstruction_summary.csv')
    frames['human'].groupby(['duration','image_id','category'])[PRIMARY+['SIM','KL']].mean().reset_index().to_csv(out/'human_per_image.csv',index=False)
    verification=dict(n_images=len(samples),n_prediction_evaluations=len(df),expected_prediction_evaluations=expected,
        n_common_complete_images=len(ids),n_common_human_images=len(human_ids),n_human_rows=len(frames['human']),n_matched_rows=len(frames['matched']),
        n_reconstruction_rows=len(frames['reconstruction']),n_exclusions=len(frames['excluded']),
        bootstrap=f'{n_boot:,} paired category-stratified image resamples; pointwise percentile intervals',
        human_uncertainty='Nested image and one-of-five participant-split resampling, paired between model and human; finite split set only',
        limitations=['Intervals condition on the retained runs and empirical prior caches.',
                     'No causal or isolated attention-stage interpretation of cumulative windows.',
                     'Exact rank AUC retains nonfixated-pixel negatives; not identical to Tuebingen all-pixel negatives.'])
    (out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--target',choices=['full','pilot'],default='full')
    p.add_argument('--output',type=Path,default=ROOT/'results/revision/full_v2')
    p.add_argument('--image-ids',nargs='+')
    p.add_argument('--summarize-only',action='store_true')
    p.add_argument('--bootstrap',type=int,default=10000)
    args=p.parse_args()
    samples=load_dataset(ROOT/'data','7s')
    if args.target=='pilot':samples=sample_pilot(samples,10)
    if args.image_ids:samples=[s for s in samples if s.image_id in args.image_ids]
    models=sorted(d.name for d in (ROOT/'results/full/predictions').iterdir() if d.is_dir())
    if args.summarize_only:summarize(args.output,samples,models,args.bootstrap);return
    print('Hashing retained inputs and preparing a versioned human index...',flush=True)
    index_path=prepare(args.output,samples,models)
    tasks=[]
    for s in samples:
        if not (args.output/'checkpoints'/f'{s.image_id}.json.gz').exists():
            with Image.open(s.heatmap_path) as im:w,h=im.size
            tasks.append((w*h,(s.image_id,s.category,s.image_path.name,models,str(args.output))))
    tasks.sort(key=lambda t:t[0],reverse=True)
    print(f'{len(tasks)}/{len(samples)} images pending, {args.workers} workers; all 9 models, 3 runs, 3 durations',flush=True)
    started=time.monotonic();done=len(samples)-len(tasks)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(str(index_path),)) as pool:
        futures=[pool.submit(one_image,t) for _,t in tasks]
        for f in as_completed(futures):
            iid,n,nh=f.result();done+=1
            if done%10==0 or done==len(samples):
                print(f'{done}/{len(samples)} images; elapsed {time.monotonic()-started:.0f}s; latest {iid}',flush=True)
    print('All image checkpoints complete. Computing paired uncertainty...',flush=True)
    summarize(args.output,samples,models,args.bootstrap)
    print(f'Completed: {args.output}',flush=True)


if __name__=='__main__':main()
