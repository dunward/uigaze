"""Offline prompt ablation under the frozen UIGaze v2 evaluation protocol.

Never import the API client. Use each model's own concurrently retained ablation
base, not the earlier full-study predictions. All contrasts are paired by image.
"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import experiments.reanalyze_full as rev
from experiments.baselines import load_map, load_fixmap
from experiments.check_revision_robustness import ImageBootstrap
from src.data_loader import load_dataset, sample_pilot
from src.saliency.generator import generate_saliency_map, PROTOCOL_VERSION

OUT = ROOT / 'results/revision/ablation_v2'
PRED = ROOT / 'results/ablation/predictions'
MODELS = ['gpt-5.4', 'claude-opus-4.6', 'qwen-3.5-plus']
MAIN_MODELS = MODELS[:2]
VARIANTS = ['base', 'first1s', 'free_n']
DURATIONS = rev.DURATIONS
METRICS = rev.METRICS
PRIMARY = rev.PRIMARY
BOOT = 10000
CONTRASTS = [('first1s', 'base'), ('free_n', 'base'), ('first1s', 'free_n')]
WINDOWS = [('1s', '3s'), ('3s', '7s'), ('1s', '7s')]


def read(path):
    return pd.read_csv(path, dtype={'image_id': str})


def source_prompts():
    """Extract retained source constants without executing model-client code."""
    tree = ast.parse((ROOT / 'src/vlm/openrouter.py').read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ['SALIENCY_PROMPT', 'MODELS']:
                constants[target.id] = ast.literal_eval(node.value)
    replacements = {
        'free_n': ('- Output 30-50 points covering all areas of high visual saliency',
                   '- Output as many points as needed to describe the attention distribution (anywhere from 5 to 80 points)'),
        'first1s': ('predict where users would look within the first few seconds.',
                    'predict where users would look within the FIRST 1 SECOND of viewing - only the initial reflexive fixations, not later exploratory gaze.'),
    }
    prompts = {'base': constants['SALIENCY_PROMPT']}
    # Verify that the replacements match the retained collection script's AST.
    collection = ast.parse((ROOT / 'experiments/run_ablation.py').read_text())
    for node in collection.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            mapping = {'FREE_N_PROMPT': 'free_n', 'FIRST1S_PROMPT': 'first1s'}
            if node.targets[0].id in mapping:
                variant = mapping[node.targets[0].id]
                assert tuple(ast.literal_eval(a) for a in node.value.args) == replacements[variant]
    for variant, (old, new) in replacements.items():
        assert prompts['base'].count(old) == 1
        prompts[variant] = prompts['base'].replace(old, new)
    return prompts, {m: constants['MODELS'][m] for m in MODELS}


def prepare():
    samples = sorted(sample_pilot(load_dataset(ROOT / 'data', '7s'), 50, 202), key=lambda s: s.image_id)
    ids = {s.image_id for s in samples}
    assert len(ids) == 200
    input_paths = [ROOT / 'data/image_types.csv', ROOT / 'results/ablation/raw_metrics.csv',
                   ROOT / 'results/ablation/summary.csv', ROOT / 'results/revision/full_v2/baselines_raw.csv']
    inventory = []
    for model in MODELS:
        for variant in VARIANTS:
            found = {p.stem.removesuffix('_run01') for p in (PRED / model / variant).glob('*_run01.json')}
            assert not found - ids, (model, variant, 'unexpected image')
            if model in MAIN_MODELS:
                assert found == ids
            for sample in samples:
                p = PRED / model / variant / f'{sample.image_id}_run01.json'
                row = dict(model=model, variant=variant, image_id=sample.image_id,
                           category=sample.category, path=str(p.relative_to(ROOT)),
                           status='missing', n_points=0, n_border_points=0, n_unique_xy=0)
                if p.exists():
                    input_paths.append(p)
                    points = json.loads(p.read_text())
                    assert isinstance(points, list)
                    arr = np.array([[q[k] for k in ['x', 'y', 'intensity']] for q in points], float).reshape(-1, 3)
                    assert np.isfinite(arr).all() and (arr >= 0).all() and (arr <= 1).all(), str(p)
                    row.update(status='valid' if len(points) else 'empty', n_points=len(points))
                    if len(points):
                        assert arr[:, 2].sum() > 0, (str(p), 'zero total intensity')
                        row.update(n_border_points=int(((arr[:, :2] == 0) | (arr[:, :2] == 1)).any(axis=1).sum()),
                                   n_unique_xy=len(np.unique(arr[:, :2], axis=0)))
                inventory.append(row)
    for sample in samples:
        for d in DURATIONS:
            input_paths.extend([ROOT / f'data/saliency_maps/heatmaps_{d}' / sample.image_path.name,
                                ROOT / f'data/saliency_maps/fixmaps_{d}' / sample.image_path.name])
    input_paths += [ROOT / f'results/full/baselines/{d}/gt_priors.npz' for d in DURATIONS]
    sources = ['experiments/reanalyze_ablation.py', 'experiments/reanalyze_full.py',
               'experiments/check_revision_robustness.py', 'experiments/baselines.py',
               'src/saliency/generator.py', 'src/metrics/evaluator.py', 'src/data_loader.py',
               'experiments/run_ablation.py', 'experiments/eval_ablation.py', 'src/vlm/openrouter.py']
    prompts, model_ids = source_prompts()
    m = dict(protocol=PROTOCOL_VERSION, n_intended_images=200, sample_seed=202,
             n_runs_per_prompt=1, models=MODELS, main_models=MAIN_MODELS, variants=VARIANTS,
             durations=DURATIONS, primary_metric='CC_partial_category', other_metrics=METRICS,
             image_sets='Within each model, intersection of nonempty predictions across all three variants; fixed across durations.',
             base_source='Same ablation collection, results/ablation/predictions/<model>/base; never substitute full-study base.',
             targets='Unchanged released UEyes maps; fixed, duration-specific leave-one-out global and category priors.',
             map_rule='40 display pixels, UEyes weighted splats and uint8 quantization; normalized x=1/y=1 placed on last pixel.',
             auc='Exact rank AUC; nonfixated pixel negatives; half credit for ties; undefined targets excluded only from NSS/AUC.',
             bootstrap=dict(n=BOOT, seed=42, unit='image, stratified by category',
                            pairing='Same image weights across variants and durations',
                            interval='pointwise 95% percentile; no multiplicity correction'),
             interaction='(variant_later - variant_earlier) - (reference_later - reference_earlier); negative means smaller score gap.',
             source_sha256={p: rev.sha(ROOT / p) for p in sources},
             input_sha256={str(p.relative_to(ROOT)): rev.sha(p) for p in sorted(set(input_paths))},
             model_ids_from_retained_source=model_ids,
             prompt_provenance='Reconstructed verbatim from retained collection/client source, not per-request logs. Parsed JSON predictions retained; no raw response text or request logs in the ablation directory.',
             limitations=['One response per image/condition: image-bootstrap uncertainty does not estimate repeated API sampling uncertainty.',
                          'Variants were collected sequentially according to retained script; no randomized order or per-request serving audit.',
                          'Qwen is supplementary because original study documented drift and available complete cases are heavily selected by failures.',
                          'Cumulative-duration targets do not identify distinct attention stages or isolate fixation count.',
                          'A CI overlapping zero does not establish no effect, equivalence, or prompt invariance.'],
             software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
             git_head_at_start=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'checkpoints').mkdir(exist_ok=True)
    manifest = OUT / 'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == m, 'Inputs or source changed: use a new output directory.'
    else:
        manifest.write_text(json.dumps(m, indent=2) + '\n')
    for source in sources:
        dest = OUT / 'source_snapshots' / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, dest)
    inv = pd.DataFrame(inventory)
    inv.to_csv(OUT / 'prediction_inventory.csv', index=False)
    inv.groupby(['model', 'variant', 'status']).size().rename('n').reset_index().to_csv(OUT / 'availability.csv', index=False)
    pd.DataFrame([dict(image_id=s.image_id, category=s.category, filename=s.image_path.name) for s in samples]).to_csv(OUT / 'intended_images.csv', index=False)
    text = m['prompt_provenance'] + '\n\n' + '\n\n'.join(f'[{v}]\n{prompts[v]}' for v in VARIANTS)
    (OUT / 'PROMPTS.txt').write_text(text)
    return samples, inv


def init_worker():
    for d in DURATIONS:
        with np.load(ROOT / f'results/full/baselines/{d}/gt_priors.npz') as z:
            rev._PRIORS[d] = {k: z[k] for k in z.files}


def one_image(task):
    iid, category, filename, available = task
    targets = {}; base_rows = []; rows = []
    for d in DURATIONS:
        gt = load_map(ROOT / f'data/saliency_maps/heatmaps_{d}' / filename)
        fix = load_fixmap(ROOT / f'data/saliency_maps/fixmaps_{d}' / filename)
        assert gt.shape == fix.shape
        priors = rev.priors_for(gt, category, d)
        target = rev.Target(gt, fix, priors); targets[d] = target
        for label, p in priors.items():
            metrics, _ = target.evaluate(rev.Prediction(p))
            for metric in PRIMARY[1:]: metrics.pop(metric)
            base_rows.append(dict(image_id=iid, category=category, duration=d,
                                  baseline='mean_gt_cat' if label == 'category' else 'mean_gt', **metrics))
    assert len({t.shape for t in targets.values()}) == 1
    h, w = gt.shape
    for model, variant in available:
        ps = json.loads((PRED / model / variant / f'{iid}_run01.json').read_text())
        points = [SimpleNamespace(**q) for q in ps]
        arr = generate_saliency_map(points, w, h, backend='sparse')
        pred = rev.Prediction(np.rint(arr * 255).astype(np.uint8))
        for d, target in targets.items():
            metrics, _ = target.evaluate(pred)
            rows.append(dict(image_id=iid, category=category, model=model, variant=variant,
                             run=1, duration=d, n_points=len(points), **metrics))
        del arr, pred
    p = OUT / 'checkpoints' / f'{iid}.json.gz'
    with gzip.open(p.with_suffix('.tmp'), 'wt') as f:
        json.dump(dict(rows=rows, baselines=base_rows), f, allow_nan=False)
    p.with_suffix('.tmp').replace(p)
    return iid, len(rows)


def summarize(samples, inventory):
    rows = []; bases = []
    for sample in samples:
        with gzip.open(OUT / 'checkpoints' / f'{sample.image_id}.json.gz', 'rt') as f:
            data = json.load(f)
        rows.extend(data['rows']); bases.extend(data['baselines'])
    raw = pd.DataFrame(rows); baselines = pd.DataFrame(bases)
    assert len(raw) == (inventory.status == 'valid').sum() * len(DURATIONS)
    assert not raw.duplicated(['image_id', 'model', 'variant', 'duration']).any()
    for metric in METRICS:
        if metric not in ['NSS', 'AUC']: assert np.isfinite(raw[metric]).all()
    raw.to_csv(OUT / 'raw_metrics.csv', index=False)
    baselines.to_csv(OUT / 'baselines_raw.csv', index=False)
    old = read(ROOT / 'results/revision/full_v2/baselines_raw.csv')
    joined = baselines.merge(old, on=['image_id', 'category', 'duration', 'baseline'], suffixes=('_new', '_ref'), validate='one_to_one')
    assert len(joined) == 200 * 3 * 2
    base_errors = {}
    for metric in METRICS[:5]:
        a, b = joined[f'{metric}_new'], joined[f'{metric}_ref']
        assert a.isna().equals(b.isna())
        base_errors[metric] = float(abs(a-b).max())
        assert base_errors[metric] < 1e-12
    summary = []; contrasts = []; durations = []; interactions = []; points = []; prior_contrasts = []
    cohort_rows = []; included = []
    for model in MODELS:
        valid = inventory[(inventory.model == model) & (inventory.status == 'valid')]
        ids = sorted(set.intersection(*(set(valid[valid.variant == v].image_id) for v in VARIANTS)))
        meta = valid.drop_duplicates('image_id').set_index('image_id').loc[ids]
        cohort = 'main' if model in MAIN_MODELS else 'supplementary_complete_cases'
        for iid, row in meta.iterrows(): cohort_rows.append(dict(model=model, cohort=cohort, image_id=iid, category=row.category))
        boot = ImageBootstrap(ids, meta.category.to_numpy(), n=BOOT, seed=42)
        subset = raw[(raw.model == model) & raw.image_id.isin(ids)].copy()
        included.append(subset)
        assert len(subset) == len(ids) * 3 * 3
        groups = {(v, d): subset[(subset.variant == v) & (subset.duration == d)].set_index('image_id').loc[ids]
                  for v in VARIANTS for d in DURATIONS}
        for v in VARIANTS:
            points.append(dict(model=model, cohort=cohort, variant=v, reference='', contrast='score', **boot.stats(groups[v, '1s'].n_points)))
            for d in DURATIONS:
                g = groups[v, d]
                for metric in METRICS:
                    summary.append(dict(model=model, cohort=cohort, variant=v, duration=d, metric=metric, **boot.stats(g[metric])))
                for label in ['mean_gt', 'mean_gt_cat']:
                    p = baselines[(baselines.duration == d) & (baselines.baseline == label)].set_index('image_id').loc[ids]
                    for metric in METRICS[:5]:
                        prior_contrasts.append(dict(model=model, cohort=cohort, variant=v, duration=d, baseline=label,
                            metric=metric, higher_is_better=metric != 'KL', **boot.stats(g[metric] - p[metric])))
            for early, late in WINDOWS:
                for metric in METRICS:
                    durations.append(dict(model=model, cohort=cohort, variant=v, earlier=early, later=late,
                        metric=metric, **boot.stats(groups[v, late][metric] - groups[v, early][metric])))
        for v, ref in CONTRASTS:
            points.append(dict(model=model, cohort=cohort, variant=v, reference=ref, contrast='difference',
                               **boot.stats(groups[v, '1s'].n_points - groups[ref, '1s'].n_points)))
            for d in DURATIONS:
                for metric in METRICS:
                    contrasts.append(dict(model=model, cohort=cohort, variant=v, reference=ref, duration=d,
                        metric=metric, **boot.stats(groups[v, d][metric] - groups[ref, d][metric])))
            for early, late in WINDOWS:
                for metric in METRICS:
                    diff = ((groups[v, late][metric] - groups[v, early][metric]) -
                            (groups[ref, late][metric] - groups[ref, early][metric]))
                    interactions.append(dict(model=model, cohort=cohort, variant=v, reference=ref, earlier=early,
                        later=late, metric=metric, **boot.stats(diff)))
    for name, records in [('summary_ci', summary), ('paired_prompt_differences', contrasts),
                           ('paired_duration_differences', durations), ('paired_gap_changes', interactions),
                           ('point_counts_ci', points), ('paired_model_minus_prior', prior_contrasts),
                           ('matched_images', cohort_rows)]:
        pd.DataFrame(records).to_csv(OUT / f'{name}.csv', index=False)
    pd.concat(included).to_csv(OUT / 'matched_raw.csv', index=False)
    pd.DataFrame(cohort_rows).groupby(['model', 'cohort', 'category']).size().rename('n').reset_index().to_csv(OUT / 'matched_counts.csv', index=False)
    # Algebraic paired contrasts must agree with differences of matched means.
    means = pd.DataFrame(summary).set_index(['model', 'variant', 'duration', 'metric'])['mean']
    max_contrast_error = 0.; max_gap_error = 0.
    for r in contrasts:
        expected = means[r['model'], r['variant'], r['duration'], r['metric']] - means[r['model'], r['reference'], r['duration'], r['metric']]
        max_contrast_error = max(max_contrast_error, abs(r['mean'] - expected))
    for r in interactions:
        a, b, m, e, l, metric = r['variant'], r['reference'], r['model'], r['earlier'], r['later'], r['metric']
        expected = (means[m, a, l, metric] - means[m, a, e, metric]) - (means[m, b, l, metric] - means[m, b, e, metric])
        max_gap_error = max(max_gap_error, abs(r['mean'] - expected))
    # No invalid fixation target is expected in this 200-image subset. If that
    # changes, interval samples remain valid but paired algebra must use its mask.
    assert raw[['NSS', 'AUC']].notna().all().all()
    assert max(max_contrast_error, max_gap_error) < 1e-12
    verification = dict(n_expected_prediction_slots=len(inventory), n_present=int((inventory.status != 'missing').sum()),
        n_missing=int((inventory.status == 'missing').sum()), n_empty=int((inventory.status == 'empty').sum()),
        n_evaluable_predictions=int((inventory.status == 'valid').sum()), n_evaluations=len(raw),
        n_matched_evaluations=sum(len(g) for g in included),
        matched_images_by_model={m: sum(r['model'] == m for r in cohort_rows) for m in MODELS},
        baseline_reproduction_max_abs_errors=base_errors, paired_difference_algebra_error=max_contrast_error,
        paired_gap_algebra_error=max_gap_error, no_model_api_import='src.vlm.openrouter' not in sys.modules)
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps(verification, indent=2), flush=True)
    focus = pd.DataFrame(contrasts)
    print(focus[(focus.metric == 'CC_partial_category') & (focus.reference == 'base')].to_string(index=False), flush=True)
    gap = pd.DataFrame(interactions)
    print(gap[(gap.metric == 'CC_partial_category') & (gap.reference == 'base') & (gap.earlier == '1s') & (gap.later == '7s')].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    samples, inventory = prepare()
    tasks = []
    for s in samples:
        available = inventory[(inventory.image_id == s.image_id) & (inventory.status == 'valid')]
        tasks.append((s.image_id, s.category, s.image_path.name, list(available[['model', 'variant']].itertuples(index=False, name=None))))
    todo = [task for task in tasks if not (OUT / 'checkpoints' / f'{task[0]}.json.gz').exists()]
    print(f'{len(todo)} pending images / {len(tasks)}; {args.workers} workers; offline only', flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        futures = [pool.submit(one_image, t) for t in todo]
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            if n % 10 == 0 or n == len(todo):
                print(f'{n}/{len(todo)} images; {time.monotonic()-start:.1f}s', flush=True)
    summarize(samples, inventory)


if __name__ == '__main__':
    main()
