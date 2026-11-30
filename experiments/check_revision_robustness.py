"""Kernel and fixed-prior case-deletion sensitivity for UIGaze protocol v2.

Offline only. Kernel audit: original 199 common run01 images, nine models,
three durations, display-pixel and image-pixel sigma 20/40/60. Case deletion:
remove the preidentified 12 reconstruction exceptions from evaluation cohorts;
keep the released targets, predictions, and empirical prior caches fixed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import experiments.reanalyze_full as rev
from experiments.baselines import load_map,load_fixmap
from src.saliency.generator import generate_saliency_map,image_sigma

BASE=ROOT/'results/revision/full_v2'
OUT=ROOT/'results/revision/robustness_v2'
METRICS=rev.METRICS
PRIMARY=rev.PRIMARY
MODEL_METRICS=METRICS[:5]
DURATIONS=rev.DURATIONS
CONDITIONS=[(unit,width) for unit in ['display_px','image_px'] for width in [20,40,60]]
BOOT=10000


def read(name,base=BASE):
    return pd.read_csv(base/name,dtype={'image_id':str})


def digest(path):
    return rev.sha(path)


def exceptions():
    d=read('reconstruction_below_099.csv')
    ids=set(d.image_id)
    assert len(ids)==12
    assert set(read('reconstruction_raw.csv').query('CC < .99').image_id)==ids
    return ids


def interval(boot):
    lo,hi=np.quantile(boot,[.025,.975])
    return float(lo),float(hi)


def sign_support(lo,hi):
    return 'above_zero' if lo>0 else 'below_zero' if hi<0 else 'overlaps_zero'


class ImageBootstrap:
    """Paired, category-stratified bootstrap; reuse draws across comparisons."""
    def __init__(self,ids,categories,n=BOOT,seed=42):
        self.ids=np.asarray(ids)
        self.cats=np.asarray(categories)
        self.n=n;self.seed=seed;self.cache={}

    def draws(self,valid):
        key=np.packbits(valid).tobytes()
        if key not in self.cache:
            cats=self.cats[valid];rng=np.random.default_rng(self.seed)
            choices=np.concatenate([rng.choice(np.flatnonzero(cats==c),
                size=(self.n,int((cats==c).sum()))) for c in sorted(set(cats))],axis=1)
            weights=np.zeros((self.n,len(cats)),dtype=float)
            for i,r in enumerate(choices):weights[i]=np.bincount(r,minlength=len(cats))/len(cats)
            self.cache[key]=weights
        return self.cache[key]

    def stats(self,values):
        values=np.asarray(values,float);valid=np.isfinite(values)
        if not valid.any():return dict(n=0,mean=np.nan,ci_low=np.nan,ci_high=np.nan,support='unavailable')
        boot=self.draws(valid)@values[valid];lo,hi=interval(boot)
        return dict(n=int(valid.sum()),mean=float(values[valid].mean()),ci_low=lo,ci_high=hi,support=sign_support(lo,hi))

    def deletion(self,values,remove):
        values=np.asarray(values,float);valid=np.isfinite(values)
        v=values[valid];keep=~np.isin(self.ids[valid],list(remove));weights=self.draws(valid)
        before=weights@v
        after=(weights[:,keep]@v[keep])/weights[:,keep].sum(axis=1)
        lo,hi=interval(after-before)
        return dict(n_before=int(valid.sum()),n_after=int(keep.sum()),
                    before_mean=float(v.mean()),after_mean=float(v[keep].mean()),
                    change=float(v[keep].mean()-v.mean()),change_ci_low=lo,change_ci_high=hi)


class NestedBootstrap:
    """Same batch/seed schedule as the completed common-human-target analysis."""
    def __init__(self,ids,categories,n=BOOT):
        self.ids=np.asarray(ids);cats=np.asarray(categories);rng=np.random.default_rng(4242)
        self.ix=[];self.splits=[]
        for start in range(0,n,250):
            count=min(250,n-start)
            ix=np.concatenate([rng.choice(np.flatnonzero(cats==c),size=(count,int((cats==c).sum())))
                               for c in sorted(set(cats))],axis=1)
            si=rng.integers(5,size=ix.shape)
            self.ix.append(ix.astype(np.int16));self.splits.append(si.astype(np.int8))

    def stats(self,matrix):
        boot=np.concatenate([matrix[ix,si].mean(axis=1) for ix,si in zip(self.ix,self.splits)])
        lo,hi=interval(boot)
        return dict(n=len(self.ids),mean=float(matrix.mean()),ci_low=lo,ci_high=hi,support=sign_support(lo,hi))

    def deletion(self,matrix,remove):
        keep=~np.isin(self.ids,list(remove));changes=[]
        for ix,si in zip(self.ix,self.splits):
            values=matrix[ix,si];valid=keep[ix]
            changes.extend((values*valid).sum(axis=1)/valid.sum(axis=1)-values.mean(axis=1))
        lo,hi=interval(changes)
        return dict(n_before=len(self.ids),n_after=int(keep.sum()),before_mean=float(matrix.mean()),
                    after_mean=float(matrix[keep].mean()),change=float(matrix[keep].mean()-matrix.mean()),
                    change_ci_low=lo,change_ci_high=hi)


def manifest(out,phase,paths,extra):
    out.mkdir(parents=True,exist_ok=True)
    sources=['experiments/check_revision_robustness.py','experiments/reanalyze_full.py',
             'src/saliency/generator.py','src/metrics/evaluator.py','experiments/baselines.py']
    m=dict(phase=phase,bootstrap=BOOT,seed=42,interval='95% percentile, pointwise; no multiplicity adjustment',
           source_sha256={p:digest(ROOT/p) for p in sources},
           input_sha256={str(p.relative_to(ROOT)):digest(p) for p in sorted(set(paths))},
           software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),**extra)
    p=out/'manifest.json'
    if p.exists():
        old=json.loads(p.read_text())
        assert old==m,'Inputs, source or analysis specification changed; use a fresh output directory'
    else:p.write_text(json.dumps(m,indent=2)+'\n')
    return m


def init_kernel():
    for d in DURATIONS:
        with np.load(ROOT/f'results/full/baselines/{d}/gt_priors.npz') as z:
            rev._PRIORS[d]={k:z[k] for k in z.files}


def kernel_image(task):
    iid,category,name,models,out=task
    targets={}
    for d in DURATIONS:
        gt=load_map(ROOT/f'data/saliency_maps/heatmaps_{d}'/name)
        fix=load_fixmap(ROOT/f'data/saliency_maps/fixmaps_{d}'/name)
        assert gt.shape==fix.shape
        targets[d]=rev.Target(gt,fix,rev.priors_for(gt,category,d))
    h,w=gt.shape
    rows=[]
    for model in models:
        ps=[SimpleNamespace(**p) for p in json.loads((ROOT/f'results/full/predictions/{model}/{iid}_run01.json').read_text())]
        assert ps
        for unit,width in CONDITIONS:
            sigma=image_sigma(w,h,width) if unit=='display_px' else float(width)
            arr=generate_saliency_map(ps,w,h,sigma=sigma,backend='sparse')
            pred=rev.Prediction(np.rint(arr*255).astype(np.uint8))
            for duration,target in targets.items():
                metrics,_=target.evaluate(pred)
                rows.append(dict(image_id=iid,category=category,model=model,run=1,
                    duration=duration,unit=unit,width=width,sigma_image_px=sigma,**metrics))
    p=Path(out)/'checkpoints'/f'{iid}.json.gz'
    with gzip.open(p.with_suffix('.tmp'),'wt') as f:json.dump(rows,f,allow_nan=False)
    p.with_suffix('.tmp').replace(p)
    return iid


def aggregate_kernel(out,meta,models,excluded):
    rows=[]
    for iid in meta.image_id:
        with gzip.open(out/'checkpoints'/f'{iid}.json.gz','rt') as f:rows.extend(json.load(f))
    raw=pd.DataFrame(rows)
    assert len(raw)==199*9*6*3
    assert not raw.duplicated(['image_id','model','duration','unit','width']).any()
    raw.to_csv(out/'raw.csv',index=False)
    full=read('models_raw.csv');reference=raw[(raw.unit=='display_px')&(raw.width==40)]
    check=reference.merge(full[full.run==1],on=['image_id','model','duration','run'],suffixes=('_audit','_full'),validate='one_to_one')
    assert len(check)==199*9*3
    errors={m:float(abs(check[m+'_audit']-check[m+'_full']).max()) for m in METRICS}
    for m in METRICS:
        assert check[m+'_audit'].isna().equals(check[m+'_full'].isna())
        assert errors[m]<1e-12,(m,errors[m])
    baselines=read('baselines_raw.csv');summary=[];paired=[];temporal=[];rankings=[]
    for cohort,ids in [('all_199',sorted(meta.image_id)),('exclude_flagged',sorted(set(meta.image_id)-excluded))]:
        mm=meta.set_index('image_id').loc[ids]
        bootstrap=ImageBootstrap(ids,mm.category.to_numpy())
        for duration in DURATIONS:
            prior={p:baselines[(baselines.duration==duration)&(baselines.baseline==p)].set_index('image_id').loc[ids]
                   for p in ['mean_gt','mean_gt_cat']}
            for p,g in prior.items():
                for metric in MODEL_METRICS:
                    summary.append(dict(cohort=cohort,duration=duration,unit='fixed',width=0,method=p,metric=metric,**bootstrap.stats(g[metric])))
            for unit,width in CONDITIONS:
                for model in models:
                    g=raw[(raw.model==model)&(raw.duration==duration)&(raw.unit==unit)&(raw.width==width)].set_index('image_id').loc[ids]
                    for metric in METRICS:
                        summary.append(dict(cohort=cohort,duration=duration,unit=unit,width=width,method=model,metric=metric,**bootstrap.stats(g[metric])))
                        if metric in MODEL_METRICS:
                            for p,base in prior.items():
                                paired.append(dict(cohort=cohort,duration=duration,unit=unit,width=width,model=model,baseline=p,
                                    metric=metric,higher_is_better=metric!='KL',**bootstrap.stats(g[metric]-base[metric])))
        for unit,width in CONDITIONS:
            for model in models:
                groups={d:raw[(raw.model==model)&(raw.duration==d)&(raw.unit==unit)&(raw.width==width)].set_index('image_id').loc[ids] for d in DURATIONS}
                for earlier,later in [('1s','3s'),('3s','7s'),('1s','7s')]:
                    for metric in PRIMARY:
                        temporal.append(dict(cohort=cohort,unit=unit,width=width,model=model,earlier=earlier,later=later,metric=metric,
                            **bootstrap.stats(groups[later][metric]-groups[earlier][metric])))
    s=pd.DataFrame(summary);s.to_csv(out/'summary_ci.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'paired_model_minus_prior.csv',index=False)
    pd.DataFrame(temporal).to_csv(out/'duration_differences.csv',index=False)
    for (cohort,duration,metric),group in s[s.method.isin(models)].groupby(['cohort','duration','metric']):
        ref=group[(group.unit=='display_px')&(group.width==40)].set_index('method')['mean'].loc[models]
        for unit,width in CONDITIONS:
            values=group[(group.unit==unit)&(group.width==width)].set_index('method')['mean'].loc[models]
            ranks=values.rank(ascending=metric=='KL',method='average')
            for model in models:rankings.append(dict(cohort=cohort,duration=duration,metric=metric,unit=unit,width=width,
                model=model,rank=float(ranks[model]),spearman_vs_display40=float(spearmanr(values,ref).statistic)))
    pd.DataFrame(rankings).to_csv(out/'rankings.csv',index=False)
    verification=dict(n_images=199,n_images_after_exclusion=199-len(set(meta.image_id)&excluded),
        n_evaluations=len(raw),n_models=len(models),n_runs=1,n_durations=3,n_kernel_conditions=6,
        display40_max_abs_error_vs_full_v2=errors,missing_location_targets=raw[raw.AUC.isna()][['image_id','duration']].drop_duplicates().to_dict('records'))
    (out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification),flush=True)


def run_kernel(workers):
    out=OUT/'kernel';meta=read('included_images.csv',ROOT/'results/revision/prior_kernel').sort_values('image_id')
    models=sorted(read('model_per_image.csv').model.unique());excluded=exceptions()
    paths=[ROOT/'results/revision/prior_kernel/included_images.csv',BASE/'models_raw.csv',BASE/'baselines_raw.csv',
           BASE/'reconstruction_below_099.csv',BASE/'reconstruction_raw.csv']
    for d in DURATIONS:paths.append(ROOT/f'results/full/baselines/{d}/gt_priors.npz')
    for r in meta.itertuples():
        for model in models:paths.append(ROOT/f'results/full/predictions/{model}/{r.image_id}_run01.json')
        for d in DURATIONS:paths.extend([ROOT/f'data/saliency_maps/heatmaps_{d}/{r.filename}',ROOT/f'data/saliency_maps/fixmaps_{d}/{r.filename}'])
    manifest(out,'kernel',paths,dict(n_images=199,models=models,durations=DURATIONS,run=1,conditions=CONDITIONS,
        fixed='Released targets, fixation maps, and duration-specific global/category priors',
        primary_family='display_px; image_px repeats the old tested units under corrected v2 construction',
        limitations=['Subset and first run only; not a full-data or multi-run kernel experiment.',
                     'Human inter-observer reference is not recomputed at each kernel; targets remain fixed.',
                     'Exclusion removes flagged evaluation images but does not rebuild priors.']))
    (out/'checkpoints').mkdir(exist_ok=True)
    meta.to_csv(out/'included_images.csv',index=False)
    tasks=[r for r in meta.itertuples() if not (out/'checkpoints'/f'{r.image_id}.json.gz').exists()]
    tasks.sort(key=lambda r:r.width*r.height,reverse=True)
    print(f'Kernel: {len(tasks)} images pending x 9 models x 6 kernels x 3 durations',flush=True)
    t=time.monotonic();done=len(meta)-len(tasks)
    with ProcessPoolExecutor(max_workers=workers,initializer=init_kernel) as pool:
        futures=[pool.submit(kernel_image,(r.image_id,r.category,r.filename,models,str(out))) for r in tasks]
        for f in as_completed(futures):
            f.result();done+=1
            if done%10==0 or done==len(meta):print(f'Kernel {done}/{len(meta)}, {time.monotonic()-t:.0f}s',flush=True)
    aggregate_kernel(out,meta,models,excluded)


def run_exclusion():
    out=OUT/'exclusion';excluded=exceptions()
    names=['model_per_image.csv','baselines_raw.csv','matched_raw.csv','matched_images.csv','matched_human_images.csv',
           'reconstruction_below_099.csv','reconstruction_raw.csv','summary_matched_ci.csv','paired_model_minus_prior.csv',
           'matched_human_comparison_ci.csv']
    manifest(out,'exclusion',[BASE/p for p in names],dict(excluded_ids=sorted(excluded),
        rule='Union of image IDs with full-pool reconstruction CC < 0.99 at any duration, fixed before this analysis',
        prior_policy='Fixed priors; remove evaluation observations only, no retraining or rebuilding the prior pool',
        human_intervals='Nested category-stratified image and one-of-five split draws, seed 4242',
        change_intervals='Shared original-cohort bootstrap draws; remove flagged image occurrences within each draw',
        limitations=['An influence diagnostic, not grounds to label released UEyes maps incorrect or delete these cases from the main analysis.',
                     'Does not measure the effect of removing these images from prior construction.']))
    data=read('model_per_image.csv');bases=read('baselines_raw.csv')
    original=read('matched_images.csv').sort_values('image_id');human_meta=read('matched_human_images.csv').sort_values('image_id')
    models=sorted(data.model.unique());summary=[];paired=[];changes=[];temporal=[];human_summary=[];human_gaps=[];rankings=[]
    boot_all=ImageBootstrap(original.image_id,original.category)
    before_ids=original.image_id.tolist();after_ids=[i for i in before_ids if i not in excluded]
    full_arrays={}
    for cohort,ids in [('all',before_ids),('exclude_12',after_ids)]:
        mm=original.set_index('image_id').loc[ids];bootstrap=ImageBootstrap(ids,mm.category)
        for duration in DURATIONS:
            prior={p:bases[(bases.duration==duration)&(bases.baseline==p)].set_index('image_id').loc[ids] for p in ['mean_gt','mean_gt_cat']}
            for p,g in prior.items():
                for metric in MODEL_METRICS:
                    summary.append(dict(cohort=cohort,duration=duration,method=p,metric=metric,**bootstrap.stats(g[metric])))
            for model in models:
                g=data[(data.model==model)&(data.duration==duration)].set_index('image_id').loc[ids]
                assert (g.n_runs==3).all()
                if cohort=='all':full_arrays[(model,duration)]=g
                for metric in METRICS:
                    summary.append(dict(cohort=cohort,duration=duration,method=model,metric=metric,**bootstrap.stats(g[metric])))
                    if cohort=='all':changes.append(dict(scope='model_score',duration=duration,method=model,baseline='',metric=metric,
                        **boot_all.deletion(g[metric],excluded)))
                    if metric in MODEL_METRICS:
                        for p,b in prior.items():
                            values=g[metric]-b[metric]
                            paired.append(dict(cohort=cohort,duration=duration,model=model,baseline=p,metric=metric,
                                higher_is_better=metric!='KL',**bootstrap.stats(values)))
                            if cohort=='all':changes.append(dict(scope='model_minus_prior',duration=duration,method=model,baseline=p,metric=metric,
                                **boot_all.deletion(values,excluded)))
        for model in models:
            for earlier,later in [('1s','3s'),('3s','7s'),('1s','7s')]:
                for metric in PRIMARY:
                    difference=full_arrays[(model,later)][metric]-full_arrays[(model,earlier)][metric]
                    temporal.append(dict(cohort=cohort,model=model,earlier=earlier,later=later,metric=metric,**bootstrap.stats(difference.loc[ids])))
                    if cohort=='all':changes.append(dict(scope='duration_difference',duration=f'{later}-{earlier}',method=model,baseline='',metric=metric,
                        **boot_all.deletion(difference,excluded)))
    summary=pd.DataFrame(summary);paired=pd.DataFrame(paired)
    summary.to_csv(out/'summary_ci.csv',index=False);paired.to_csv(out/'paired_model_minus_prior.csv',index=False)
    pd.DataFrame(temporal).to_csv(out/'duration_differences.csv',index=False)
    # Verify the unchanged cohort reproduces the previous full-data statistics.
    old=read('summary_matched_ci.csv')
    j=summary[summary.cohort=='all'].merge(old,on=['duration','method','metric'],suffixes=('_audit','_full'),validate='one_to_one')
    assert len(j)==len(summary[summary.cohort=='all'])
    reproduction={k:float(abs(j[k+'_audit']-j[k+'_full']).max()) for k in ['mean','ci_low','ci_high','n']}
    assert max(reproduction.values())<1e-12,reproduction
    hm=read('matched_raw.csv');hid=human_meta.image_id.tolist();hid_clean=[i for i in hid if i not in excluded]
    hmeta=human_meta.set_index('image_id')
    nested={label:NestedBootstrap(ids,hmeta.loc[ids].category.to_numpy()) for label,ids in [('all',hid),('exclude_12',hid_clean)]}
    for duration in DURATIONS:
        wanted=pd.MultiIndex.from_product([hid,range(5)],names=['image_id','split'])
        reference=hm[(hm.duration==duration)&(hm.model=='human_A')].set_index(['image_id','split']).loc[wanted]
        for model in models+['human_A']:
            group=hm[(hm.duration==duration)&(hm.model==model)].set_index(['image_id','split']).loc[wanted]
            if model!='human_A':assert (group.n_runs==3).all()
            for metric in PRIMARY:
                matrix=group[metric].to_numpy().reshape(len(hid),5)
                ref=reference[metric].to_numpy().reshape(len(hid),5)
                keep=~np.isin(hid,list(excluded))
                for label,mask in [('all',np.ones(len(hid),dtype=bool)),('exclude_12',keep)]:
                    human_summary.append(dict(cohort=label,duration=duration,model=model,metric=metric,**nested[label].stats(matrix[mask])))
                    human_gaps.append(dict(cohort=label,duration=duration,model=model,metric=metric,**nested[label].stats((matrix-ref)[mask])))
                changes.append(dict(scope='human_target_score',duration=duration,method=model,baseline='',metric=metric,
                    **nested['all'].deletion(matrix,excluded)))
                changes.append(dict(scope='model_minus_human',duration=duration,method=model,baseline='human_A',metric=metric,
                    **nested['all'].deletion(matrix-ref,excluded)))
        print(f'Exclusion: human comparison {duration} complete',flush=True)
    hs=pd.DataFrame(human_summary);hg=pd.DataFrame(human_gaps)
    hs.to_csv(out/'human_summary_ci.csv',index=False);hg.to_csv(out/'paired_model_minus_human.csv',index=False)
    old_h=read('matched_human_comparison_ci.csv')
    j=hs[hs.cohort=='all'].merge(old_h,on=['duration','model','metric'],suffixes=('_audit','_full'),validate='one_to_one')
    human_reproduction={k:float(abs(j[k+'_audit']-j[k+'_full']).max()) for k in ['mean','ci_low','ci_high','n']}
    assert max(human_reproduction.values())<1e-12,human_reproduction
    pd.DataFrame(changes).to_csv(out/'paired_deletion_changes.csv',index=False)
    for (duration,metric),group in summary[summary.method.isin(models)].groupby(['duration','metric']):
        a=group[group.cohort=='all'].set_index('method')['mean'].loc[models]
        b=group[group.cohort=='exclude_12'].set_index('method')['mean'].loc[models]
        for model in models:rankings.append(dict(duration=duration,metric=metric,model=model,
            rank_before=float(a.rank(ascending=metric=='KL')[model]),rank_after=float(b.rank(ascending=metric=='KL')[model]),
            spearman=float(spearmanr(a,b).statistic)))
    pd.DataFrame(rankings).to_csv(out/'rankings.csv',index=False)
    transitions=[]
    for label,frame,keys in [('model_prior',paired,['duration','model','baseline','metric']),
                              ('model_human',hg,['duration','model','metric']),
                              ('duration',pd.DataFrame(temporal),['model','earlier','later','metric'])]:
        a=frame[frame.cohort=='all'];b=frame[frame.cohort=='exclude_12']
        j=a.merge(b,on=keys,suffixes=('_before','_after'),validate='one_to_one')
        for r in j[j.support_before!=j.support_after].to_dict('records'):transitions.append(dict(comparison=label,**r))
    pd.DataFrame(transitions).to_csv(out/'interval_classification_changes.csv',index=False)
    details=read('reconstruction_raw.csv');details=details[details.image_id.isin(excluded)]
    details.to_csv(out/'excluded_images_all_durations.csv',index=False)
    original[~original.image_id.isin(excluded)].to_csv(out/'retained_model_images.csv',index=False)
    human_meta[~human_meta.image_id.isin(excluded)].to_csv(out/'retained_human_images.csv',index=False)
    verification=dict(n_flagged_images=len(excluded),n_model_before=len(before_ids),n_model_after=len(after_ids),
        n_human_before=len(hid),n_human_after=len(hid_clean),n_classification_changes=len(transitions),
        unchanged_cohort_reproduction_errors=reproduction,unchanged_human_reproduction_errors=human_reproduction,
        prior_pool_recomputed=False)
    (out/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['kernel','exclusion'],required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if args.phase=='kernel':run_kernel(args.workers)
    else:run_exclusion()


if __name__=='__main__':main()
