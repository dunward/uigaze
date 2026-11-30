"""Offline parser, collection-period and coordinate-scale sensitivity (v2).

Uses retained April parsed points and August message content. Extracts only
parser ASTs, never imports the API client. Existing v2 score files stay frozen.
"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import dataclasses
import contextlib
import gzip
import hashlib
import json
import io
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import experiments.reanalyze_full as rev
from experiments.baselines import load_map, load_fixmap
from experiments.check_revision_robustness import ImageBootstrap
from src.data_loader import load_dataset
from src.saliency.generator import generate_saliency_map, PROTOCOL_VERSION

OUT = ROOT / 'results/revision/parser_time_v2'
META = ROOT / 'results/revision/reproducibility_v2'
MODELS = ['gemini-3.1-flash-lite', 'gemini-3.1-pro', 'ui-tars-1.5']
REPEATED = ['gpt-5.4', 'claude-opus-4.6', 'qwen-3.5-plus']
CONDITIONS = ['apr_clamped', 'aug_clamped', 'aug_corrected', 'aug_alternative']
CONTRASTS = [('aug_corrected', 'aug_clamped', 'parser_same_response'),
             ('aug_clamped', 'apr_clamped', 'collection_period_clamp_fixed'),
             ('aug_corrected', 'apr_clamped', 'combined_change'),
             ('aug_alternative', 'aug_corrected', 'alternative_minus_chosen'),
             ('aug_alternative', 'aug_clamped', 'alternative_minus_clamped')]
METRICS = rev.METRICS
BOOT = 10000
_NEW = {}; _OLD = {}; _REF = {}


def read(path): return pd.read_csv(path, dtype={'image_id': str})
def dump(name, value): (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
def signature(points): return tuple((float(p.x), float(p.y), float(p.intensity)) for p in points)


def parsers():
    namespaces = []
    for source in [ROOT/'src/vlm/openrouter.py', META/'source_snapshots/client_april.py']:
        keep = []
        for node in ast.parse(source.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in [
                    'GazePoint', '_axis_divisor', '_rescale_value', '_parse_gaze_points']:
                keep.append(node)
            if isinstance(node, ast.Assign) and any(isinstance(n, ast.Name) and n.id == '_PIXEL_COORD_MODELS' for n in node.targets):
                keep.append(node)
        ns = {'dataclass': dataclasses.dataclass, 'json': json}
        exec(compile(ast.Module(body=keep, type_ignores=[]), 'offline_retained_parser', 'exec'), ns)
        namespaces.append(ns)
    legacy = next(n for n in ast.parse((ROOT/'experiments/parser_vs_time.py').read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == 'parse_old')
    ns = {'json': json, 'GazePoint': namespaces[0]['GazePoint']}
    exec(compile(ast.Module(body=[legacy], type_ignores=[]), 'retained_comparison_clamp', 'exec'), ns)
    namespaces[0]['legacy_clamp'] = ns['parse_old']
    return namespaces


def alternate(raw, width, height, model, ns):
    data = json.loads(raw)
    if isinstance(data, dict): data = next(v for v in data.values() if isinstance(v, list))
    valid = [p for p in data if isinstance(p, dict) and all(k in p for k in ['x', 'y', 'intensity'])]
    assert valid, 'No valid points in retained response'
    vals = {k: [float(p[k]) for p in valid] for k in ['x', 'y', 'intensity']}
    axes = {}; audit = []
    for axis, dim in [('x', width), ('y', height)]:
        v = vals[axis]; chosen = ns['_axis_divisor'](v, dim, model); maximum = max(abs(x) for x in v)
        # Reproduce the historical alternative rule. The threshold concerns the
        # maximum absolute coordinate, NOT statistical spread or ground truth.
        candidates = list(dict.fromkeys(d for d in [1., 10., 100., 1000., float(dim)] if .30 <= maximum / d <= 1.))
        others = [d for d in candidates if abs(d - chosen) > 1e-9]
        alt = max(others, key=lambda d: abs(maximum/d-maximum/chosen)) if others else chosen
        axes[axis] = alt
        scaled = [ns['_rescale_value'](x, chosen) for x in v]
        audit.append(dict(axis=axis, chosen_divisor=chosen, alternative_divisor=alt,
            plausible_divisors=json.dumps(candidates), n_unique_candidates=len(candidates),
            chosen_is_candidate=chosen in candidates, divisor_changed=alt != chosen,
            n_coordinates=len(v), before_outside=sum(x < 0 or x > 1 for x in v),
            rescaled_before_clamp_outside=sum(x < 0 or x > 1 for x in scaled)))
    di = ns['_axis_divisor'](vals['intensity'], None, None)
    clip = lambda x, d: max(0., min(1., ns['_rescale_value'](x, d)))
    points = [SimpleNamespace(x=clip(x, axes['x']), y=clip(y, axes['y']), intensity=clip(i, di))
              for x, y, i in zip(vals['x'], vals['y'], vals['intensity'])]
    return points, audit


def prepare():
    samples = sorted(load_dataset(ROOT/'data', '7s'), key=lambda s: s.image_id)
    assert len(samples) == 1980
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'checkpoints').mkdir(exist_ok=True)
    paths = [ROOT/'data/image_types.csv', ROOT/'results/revision/full_v2/models_raw.csv',
             ROOT/'results/revision/full_v2/baselines_raw.csv', ROOT/'results/revision/full_v2/manifest.json',
             ROOT/'results/revision/full_v2/matched_images.csv', ROOT/'results/revision/ablation_v2/raw_metrics.csv',
             ROOT/'results/revision/ablation_v2/prediction_inventory.csv', ROOT/'results/revision/ablation_v2/manifest.json',
             META/'image_encoding_audit.csv', META/'collections.csv', META/'prompt_manifest.json']
    if (OUT/'checkpoint_migration_verification.json').exists(): paths.append(OUT/'checkpoint_migration_verification.json')
    inventory = []
    for s in samples:
        paths.append(s.image_path)
        for d in rev.DURATIONS:
            paths += [ROOT/f'data/saliency_maps/{kind}_{d}'/s.image_path.name for kind in ['heatmaps', 'fixmaps']]
        for m in MODELS:
            for run in [1, 2, 3]:
                names = dict(april=f'results/full/predictions_clamped_backup/{m}/{s.image_id}_run{run:02d}.json',
                             raw=f'results/full/raw_responses/{m}/run{run:02d}/{s.image_id}.txt',
                             current=f'results/full/predictions/{m}/{s.image_id}_run{run:02d}.json')
                present = {k: (ROOT/v).is_file() for k, v in names.items()}
                assert present['april'] and present['raw'] == present['current'], (m, s.image_id, run)
                paths += [ROOT/v for k, v in names.items() if present[k]]
                inventory.append(dict(image_id=s.image_id, category=s.category, model=m, run=run,
                                      status='paired' if present['raw'] else 'missing_august', **names))
    paths += [ROOT/f'results/full/baselines/{d}/gt_priors.npz' for d in rev.DURATIONS]
    # Retain and check the prediction inputs behind the reused period scores.
    intended = read(ROOT/'results/revision/ablation_v2/prediction_inventory.csv')
    for r in intended[intended.variant == 'base'].itertuples():
        for run in [1, 2, 3]:
            p = ROOT/f'results/full/predictions/{r.model}/{r.image_id}_run{run:02d}.json'
            if p.exists(): paths.append(p)
        p = ROOT/r.path
        if p.exists(): paths.append(p)
    sources = ['experiments/reanalyze_parser_time.py', 'experiments/reanalyze_full.py',
        'experiments/check_revision_robustness.py', 'experiments/baselines.py', 'src/data_loader.py',
        'src/saliency/generator.py', 'src/metrics/evaluator.py', 'src/vlm/openrouter.py',
        'experiments/parser_vs_time.py', 'experiments/scale_sensitivity.py', 'experiments/audit_scale_inference.py',
        'results/revision/reproducibility_v2/source_snapshots/client_april.py']
    hashes = {str(p.relative_to(ROOT)): rev.sha(p) for p in sorted(set(paths))}
    # Frozen score reuse is accepted only when its data/code inputs still match.
    n_upstream = 0
    for folder in ['full_v2', 'ablation_v2']:
        prior = json.loads((ROOT/f'results/revision/{folder}/manifest.json').read_text())
        for key in ['input_sha256', 'source_sha256']:
            for rel, expected in prior[key].items():
                if rel in hashes or (key == 'source_sha256' and rel in sources):
                    actual = hashes.get(rel) or rev.sha(ROOT/rel)
                    assert actual == expected, (folder, rel, 'upstream input changed')
                    n_upstream += 1
    inv = pd.DataFrame(inventory)
    assert (inv.status == 'paired').sum() == 17807
    manifest = dict(audit_date='2026-11-10', protocol=PROTOCOL_VERSION, models=MODELS,
        conditions=CONDITIONS, durations=rev.DURATIONS, metrics=METRICS, primary='CC_partial_category',
        map_rule='40 display pixels; UEyes weighted splat, uint8, exact-rank AUC with half credit for ties',
        comparison='Per model, identical image sets with all three runs in every condition; average runs before image bootstrap.',
        missing_cell='April raw messages unavailable: April/new-parser cell cannot be reconstructed.',
        parser_source='AST-extracted August parser and historical parser_vs_time.py clamp comparison (both skip malformed point entries). Strict April parser failures are separately recorded; strict-compatible cohort is a sensitivity. No API/client imports.',
        strict_parser_note='648 August messages have one malformed point (4 Gemini Pro, 644 UI-TARS). Actual April parser would fail on them; clamping after valid-point filtering is an offline counterfactual, not successful execution of that strict parser.',
        checkpoint_provenance='Initial strict-parser attempt is archived under attempt_history/strict_parser_v1. Successful checkpoints contained no malformed entries; those numeric results are identical under the explicit valid-point-filtered clamp comparison and are retained with migration verification.',
        alternative='Historical .30 <= max(abs(coordinate))/divisor <= 1 candidate rule; choose maximum normalized-coordinate displacement from chosen divisor. Not worst metric score, not a correctness guarantee. Intensity rule held fixed.',
        temporal_repeated='August ablation base versus April full predictions on matched nonempty base images; April 3-run mean, plus run01 sensitivity. No per-call pairing across months.',
        uncertainty=dict(n=BOOT, seed=42, unit='paired image, stratified by UI category', interval='pointwise 95% percentile, no multiplicity correction', conditional_on='fixed retained runs, empirical priors and targets; not serving-stack or future-query uncertainty'),
        limitations=['Month labels from retained collection provenance, not exact request timestamps.',
            'Cross-month differences may mix serving drift, stochastic sampling and collection configuration; not a causal time effect.',
            'Two source images trigger August re-encoding; exclude them as a period-comparison sensitivity.',
            'Repeated base collection lacks raw messages; cannot independently reparse August GPT/Claude/Qwen under the April parser.',
            'Qwen paired period scores are conditional on August response availability; they do not represent all intended 200 images.',
            'No equivalence margin or equivalence test; an interval overlapping zero does not establish temporal stability.'],
        input_sha256=hashes, source_sha256={p: rev.sha(ROOT/p) for p in sources}, upstream_checks=n_upstream,
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        git_head_at_start=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    f = OUT/'manifest.json'
    if f.exists(): assert json.loads(f.read_text()) == manifest, 'Inputs or source changed; use a fresh result folder.'
    else: dump('manifest.json', manifest)
    for p in sources:
        dest=OUT/'source_snapshots'/p; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT/p, dest)
    inv.to_csv(OUT/'prediction_inventory.csv', index=False)
    pd.DataFrame([dict(image_id=s.image_id, category=s.category, filename=s.image_path.name) for s in samples]).to_csv(OUT/'images.csv', index=False)
    print(json.dumps(dict(prepared=len(samples), retained_raw=17807, input_hashes=len(hashes), upstream_checks=n_upstream)), flush=True)
    return samples


def init_worker():
    global _NEW, _OLD, _REF
    _NEW, _OLD = parsers()
    for d in rev.DURATIONS:
        with np.load(ROOT/f'results/full/baselines/{d}/gt_priors.npz') as z: rev._PRIORS[d] = {k: z[k] for k in z.files}
    df = read(ROOT/'results/revision/full_v2/models_raw.csv')
    df = df[df.model.isin(MODELS)].replace({np.nan: None})
    _REF = {(r['image_id'],r['model'],r['run'],r['duration']): {m:r[m] for m in METRICS} for r in df.to_dict('records')}


def one_image(task):
    iid, category, name = task
    with Image.open(ROOT/'data/images'/name) as im: w, h = im.size
    targets = {}
    for d in rev.DURATIONS:
        gt = load_map(ROOT/f'data/saliency_maps/heatmaps_{d}'/name); fix = load_fixmap(ROOT/f'data/saliency_maps/fixmaps_{d}'/name)
        assert gt.shape == fix.shape == (h,w)
        targets[d] = rev.Target(gt,fix,rev.priors_for(gt,category,d))
    scores = {}; rows = []; axes = []; audit = []; computed = reused = 0
    for m in MODELS:
        for run in [1,2,3]:
            rawpath=ROOT/f'results/full/raw_responses/{m}/run{run:02d}/{iid}.txt'
            if not rawpath.exists(): continue
            raw = rawpath.read_text()
            with contextlib.redirect_stdout(io.StringIO()):
                chosen = _NEW['_parse_gaze_points'](raw, image_size=(w,h), model=m)
            stored = [SimpleNamespace(**p) for p in json.loads((ROOT/f'results/full/predictions/{m}/{iid}_run{run:02d}.json').read_text())]
            assert signature(chosen) == signature(stored), (m, iid, run, 'parser replay mismatch')
            old = _NEW['legacy_clamp'](raw)
            data=json.loads(raw)
            if isinstance(data,dict): data=next(v for v in data.values() if isinstance(v,list))
            invalid=sum(not (isinstance(p,dict) and all(k in p for k in ['x','y','intensity'])) for p in data)
            try:
                strict=_OLD['_parse_gaze_points'](raw)
                assert signature(strict)==signature(old)
                strict_ok=True
            except (KeyError,TypeError,ValueError):
                assert invalid>0; strict_ok=False
            alt, aa = alternate(raw, w, h, m, _NEW)
            april = [SimpleNamespace(**p) for p in json.loads((ROOT/f'results/full/predictions_clamped_backup/{m}/{iid}_run{run:02d}.json').read_text())]
            scores[signature(chosen)] = {d: _REF[iid,m,run,d] for d in rev.DURATIONS}
            for a in aa: axes.append(dict(image_id=iid,category=category,model=m,run=run,**a))
            audit.append(dict(image_id=iid,category=category,model=m,run=run,n_points=len(chosen),
                current_parser_matches_retained=True, old_equals_chosen=signature(old)==signature(chosen),
                alternate_equals_chosen=signature(alt)==signature(chosen),
                malformed_points=invalid,strict_april_parser_succeeds=strict_ok))
            for condition, points in zip(CONDITIONS, [april,old,chosen,alt]):
                sig = signature(points); assert sig
                if sig not in scores:
                    arr=generate_saliency_map(points,w,h,backend='sparse')
                    pred=rev.Prediction(np.rint(arr*255).astype(np.uint8))
                    scores[sig]={d: target.evaluate(pred)[0] for d,target in targets.items()}
                    del arr,pred; computed += 1
                else: reused += 1
                for d in rev.DURATIONS:
                    rows.append(dict(image_id=iid,category=category,model=m,run=run,condition=condition,duration=d,**scores[sig][d]))
    p=OUT/'checkpoints'/f'{iid}.json.gz'
    with gzip.open(p.with_suffix('.tmp'), 'wt') as f: json.dump(dict(rows=rows,axes=axes,audit=audit,computed=computed,reused=reused), f, allow_nan=False)
    p.with_suffix('.tmp').replace(p)
    return iid,computed


def summarize():
    rows=[]; axes=[]; audit=[]; computed=reused=0
    meta=read(OUT/'images.csv')
    for iid in meta.image_id:
        with gzip.open(OUT/'checkpoints'/f'{iid}.json.gz','rt') as f: obj=json.load(f)
        # Initial-attempt checkpoints exist only for strictly parseable images;
        # the migration audit independently checks every retained response.
        for r in obj['audit']:
            r.setdefault('malformed_points',0);r.setdefault('strict_april_parser_succeeds',True)
        rows+=obj['rows'];axes+=obj['axes'];audit+=obj['audit'];computed+=obj['computed'];reused+=obj['reused']
    raw=pd.DataFrame(rows); aa=pd.DataFrame(axes); au=pd.DataFrame(audit)
    assert len(raw)==17807*4*3 and len(au)==17807 and len(aa)==35614
    assert int(au.malformed_points.sum())==648 and int((~au.strict_april_parser_succeeds).sum())==648
    assert not raw.duplicated(['image_id','model','run','condition','duration']).any()
    raw.to_csv(OUT/'raw_metrics.csv', index=False); aa.to_csv(OUT/'axis_audit.csv',index=False);au.to_csv(OUT/'response_audit.csv',index=False)
    count=au.groupby(['model','image_id']).size()
    averaged=raw.groupby(['model','image_id','category','condition','duration'],as_index=False)[METRICS].mean()
    averaged.to_csv(OUT/'per_image.csv',index=False)
    common=set(read(ROOT/'results/revision/full_v2/matched_images.csv').image_id)
    enc=read(META/'image_encoding_audit.csv'); changed=set(enc[enc.august_reencode].image_id); assert len(changed)==2
    summaries=[]; differences=[]; cohorts=[]; identity_errors=[]
    for model in MODELS:
        complete=set(count[model][count[model]==3].index)
        malformed=set(au[(au.model==model)&(~au.strict_april_parser_succeeds)].image_id)
        for cohort, ids in [('complete_three_runs',complete),('common_full_v2',complete&common),('exclude_reencoded',complete-changed),('strict_parser_compatible',complete-malformed)]:
            ids=sorted(ids); cats=meta.set_index('image_id').loc[ids].category.to_numpy()
            boot=ImageBootstrap(ids,cats,n=BOOT,seed=42)
            for iid,c in zip(ids,cats):cohorts.append(dict(model=model,cohort=cohort,image_id=iid,category=c))
            for d in rev.DURATIONS:
                groups={c:averaged[(averaged.model==model)&(averaged.condition==c)&(averaged.duration==d)].set_index('image_id').loc[ids] for c in CONDITIONS}
                for metric in METRICS:
                    for c in CONDITIONS:summaries.append(dict(model=model,cohort=cohort,duration=d,condition=c,metric=metric,**boot.stats(groups[c][metric])))
                    for a,b,label in CONTRASTS:
                        differences.append(dict(model=model,cohort=cohort,duration=d,contrast=label,condition=a,reference=b,metric=metric,**boot.stats(groups[a][metric]-groups[b][metric])))
                    total=groups['aug_corrected'][metric]-groups['apr_clamped'][metric]
                    parts=(groups['aug_corrected'][metric]-groups['aug_clamped'][metric])+(groups['aug_clamped'][metric]-groups['apr_clamped'][metric])
                    identity_errors.append(float(abs(total-parts).max()))
            del boot
    for name,records in [('summary_ci',summaries),('paired_differences',differences),('matched_images',cohorts)]:pd.DataFrame(records).to_csv(OUT/f'{name}.csv',index=False)
    temporal_period()
    # This new folder adds to, rather than rewrites, the earlier release inventory.
    dump('analysis_verification.json',dict(raw_responses=17807,raw_metric_rows=len(raw),axes=len(aa),
        parser_replay_mismatches=int((~au.current_parser_matches_retained).sum()),computed_maps=computed,reused_maps=reused,
        strict_april_parser_failures=int((~au.strict_april_parser_succeeds).sum()),
        max_three_cell_identity_error=max(identity_errors),all_point_changes_indexed=True,
        metric_scope='Existing v2 evaluation implementation; independent checks are in independent_verification.json.'))
    print('Aggregation and period comparisons complete',flush=True)


def temporal_period():
    old=read(ROOT/'results/revision/full_v2/models_raw.csv'); new=read(ROOT/'results/revision/ablation_v2/raw_metrics.csv')
    inv=read(ROOT/'results/revision/ablation_v2/prediction_inventory.csv'); inv=inv[inv.variant=='base']
    summaries=[]; differences=[]; correlations=[]; paired=[]; availability=[]
    for m in REPEATED:
        ii=inv[inv.model==m]; valid=set(ii[ii.status=='valid'].image_id)
        cnt=old[(old.model==m)&(old.duration=='7s')].groupby('image_id').size(); ids=sorted(valid&set(cnt[cnt==3].index))
        cats=ii.set_index('image_id').loc[ids].category.to_numpy(); boot=ImageBootstrap(ids,cats,n=BOOT,seed=42)
        availability.append(dict(model=m,intended=len(ii),valid_august=len(valid),empty_august=int((ii.status=='empty').sum()),missing_august=int((ii.status=='missing').sum()),paired_images=len(ids)))
        for d in rev.DURATIONS:
            apr=old[(old.model==m)&(old.duration==d)&old.image_id.isin(ids)]
            mean=apr.groupby('image_id')[METRICS].mean().loc[ids]; run1=apr[apr.run==1].set_index('image_id').loc[ids]
            aug=new[(new.model==m)&(new.variant=='base')&(new.duration==d)].set_index('image_id').loc[ids]
            for tag,frame in [('apr_mean3',mean),('apr_run1',run1),('aug_base1',aug)]:
                for iid,cat in zip(ids,cats):paired.append(dict(model=m,image_id=iid,category=cat,duration=d,condition=tag,**{metric:float(frame.loc[iid,metric]) for metric in METRICS}))
                for metric in METRICS:summaries.append(dict(model=m,duration=d,condition=tag,metric=metric,**boot.stats(frame[metric])))
            for tag,frame in [('apr_mean3',mean),('apr_run1',run1)]:
                for metric in METRICS:
                    differences.append(dict(model=m,duration=d,reference=tag,metric=metric,**boot.stats(aug[metric]-frame[metric])))
            for metric in rev.PRIMARY:
                x=mean[metric].to_numpy(); y=aug[metric].to_numpy(); w=boot.draws(np.isfinite(x)&np.isfinite(y))
                mx=w@x; my=w@y; cov=w@(x*y)-mx*my; den=np.sqrt(np.maximum(0,w@(x*x)-mx*mx)*np.maximum(0,w@(y*y)-my*my))
                rr=cov/den; lo,hi=np.quantile(rr,[.025,.975])
                correlations.append(dict(model=m,duration=d,metric=metric,n=len(ids),r=float(np.corrcoef(x,y)[0,1]),ci_low=float(lo),ci_high=float(hi)))
        del boot
    for name,records in [('period_summary_ci',summaries),('period_paired_differences',differences),('period_correlations',correlations),('period_paired_scores',paired),('period_availability',availability)]:pd.DataFrame(records).to_csv(OUT/f'{name}.csv',index=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--phase',choices=['all','compute','summarize'],default='all');a=p.parse_args()
    if a.phase in ['all','compute']:
        samples=prepare();pending=[(s.image_id,s.category,s.image_path.name) for s in samples if not (OUT/'checkpoints'/f'{s.image_id}.json.gz').exists()]
        start=time.time(); print(f'{len(pending)} pending images; {a.workers} workers',flush=True)
        with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker) as ex:
            for n,f in enumerate(as_completed([ex.submit(one_image,t) for t in pending]),1):
                f.result()
                if n%25==0 or n==len(pending):print(f'{n}/{len(pending)} images; elapsed {time.time()-start:.0f}s',flush=True)
    if a.phase in ['all','summarize']:summarize()


if __name__=='__main__':main()
