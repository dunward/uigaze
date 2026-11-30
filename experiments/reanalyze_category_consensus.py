"""Offline, matched-target category comparisons and image-level consensus audit.

Reuses the frozen full_v2 image/split scores. No model calls or source-map edits.
Category intervals replicate the previous one-of-five split bootstrap. Pearson
associations use five-split image means, with image intervals and a separate
five-draw finite-split sensitivity (not a bootstrap of independent participants).
"""
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.reanalyze_full import sha

BASE = ROOT / 'results/revision/full_v2'
OUT = ROOT / 'results/revision/category_consensus_v2'
METRICS = ['CC', 'CC_partial_global', 'CC_partial_category']
CATS = ['desktop', 'mobile', 'poster', 'web']
DURATIONS = ['1s', '3s', '7s']
BOOT = 10000


def read(name):
    return pd.read_csv(BASE / name, dtype={'image_id': str})


def ci(values, point):
    assert np.isfinite(values).all()
    lo, hi = np.quantile(values, [.025, .975])
    return dict(mean=float(point), ci_low=float(lo), ci_high=float(hi),
                support='above_zero' if lo > 0 else 'below_zero' if hi < 0 else 'overlaps_zero')


def prepare():
    inputs = ['matched_raw.csv', 'matched_human_images.csv', 'model_per_image.csv', 'baselines_raw.csv',
              'human_raw.csv', 'human_per_image.csv', 'reconstruction_below_099.csv',
              'matched_human_comparison_ci.csv', 'manifest.json']
    sources = ['experiments/reanalyze_category_consensus.py', 'experiments/reanalyze_full.py',
               'src/saliency/generator.py', 'src/saliency/ueyes.py', 'src/metrics/evaluator.py']
    meta = read('matched_human_images.csv').sort_values('image_id').reset_index(drop=True)
    excluded = set(read('reconstruction_below_099.csv').image_id)
    assert len(meta) == 1942 and len(excluded) == 12 and excluded <= set(meta.image_id)
    matched = read('matched_raw.csv')
    models = sorted(set(matched.model) - {'human_A'})
    methods = ['human_A'] + models
    wanted = pd.MultiIndex.from_product([meta.image_id, range(5)], names=['image_id', 'split'])
    tensors = {}
    for d in DURATIONS:
        block = []
        for method in methods:
            g = matched[(matched.duration == d) & (matched.model == method) & matched.image_id.isin(meta.image_id)].set_index(['image_id', 'split'])
            assert not g.index.duplicated().any() and set(g.index) == set(wanted)
            g = g.loc[wanted]
            assert (g.n_runs == (1 if method == 'human_A' else 3)).all()
            assert np.array_equal(g.category.to_numpy(), np.repeat(meta.category.to_numpy(), 5))
            block.append(g[METRICS].to_numpy().reshape(len(meta), 5, 3))
        tensors[d] = np.concatenate(block, axis=2)
        assert np.isfinite(tensors[d]).all()
    human = read('human_raw.csv')
    for d in DURATIONS:
        ref = human[(human.duration == d) & human.image_id.isin(meta.image_id)].set_index(['image_id', 'split']).loc[wanted]
        assert np.max(abs(tensors[d][:, :, :3] - ref[METRICS].to_numpy().reshape(len(meta), 5, 3))) < 1e-14
    manifest = dict(
        protocol='ueyes-display40-uint8-v2', n_common_images=1942, n_after_fixed_case_exclusion=1930,
        n_model_runs=3, n_participant_splits=5, models=models, metrics=METRICS,
        category_durations=DURATIONS, consensus_duration='7s',
        excluded_ids=sorted(excluded), exclusion='Remove evaluation cases only; keep released maps, priors and retained split assignments fixed.',
        category_target='For each image/split, human A and all models predict the same reconstructed B; equal weight per image and average five splits.',
        category_bootstrap='10,000 category-stratified image draws; choose one of five paired splits per image occurrence; seed 4242; batch 250, replicates full_v2 schedule.',
        category_contrasts='web minus desktop/mobile/poster; categories contain different images, resampled independently; model/human comparisons remain paired within image/split.',
        category_interaction='(model-human)_web minus (model-human)_other; same paired draws within each category.',
        consensus_definitions=[
            'Main: per-image raw human inter-observer CC versus per-image model alignment on the same B, averaged over five splits.',
            'Matched-prior sensitivity: correlate human and model partial CC with the same prior control.',
            'Original-style companion: human IOC versus models and both priors scored against the same released full-pool target. Do not compare absolute score levels with split-half IOC.',
            'Within-category association: Pearson correlation after subtracting category means from both variables; recompute centering within each resample.'],
        consensus_bootstrap='10,000 stratified image draws of five-split means, seed 4243, batch 50. Additional finite-split sensitivity resamples five paired splits per image occurrence and averages them before recomputing correlation.',
        interval='Pointwise percentile 95%; no multiplicity adjustment or causal attribution.',
        limitations=[
            'Five participant partitions overlap and are not independent participant samples; nested split intervals characterize finite partition sensitivity, not full participant-population uncertainty.',
            'Same-B human/model associations share a target and can reflect target quality as well as predictions; released-target companion still shares the same participant pool.',
            'Images and participants come from one retained dataset; bootstrap conditions on empirical priors and the three retained model runs.',
            'Reliability rescaling is a legacy descriptive sensitivity, not a decomposition of the association or a validated lower bound.'],
        source_sha256={p: sha(ROOT / p) for p in sources},
        input_sha256={str((BASE / p).relative_to(ROOT)): sha(BASE / p) for p in inputs},
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        git_head_at_start=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / 'manifest.json'
    if f.exists(): assert json.loads(f.read_text()) == manifest, 'Inputs or protocol changed; use a fresh output folder.'
    else: f.write_text(json.dumps(manifest, indent=2) + '\n')
    for source in sources:
        dest = OUT / 'source_snapshots' / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, dest)
    meta.to_csv(OUT / 'matched_images.csv', index=False)
    meta[~meta.image_id.isin(excluded)].to_csv(OUT / 'matched_images_exclude_12.csv', index=False)
    return meta, methods, tensors, excluded


def category_analysis(meta, methods, tensors, excluded):
    summaries = []; human_gaps = []; contrasts = []; interactions = []; ranks = []; pooled = []
    reproduction = 0.
    original = read('matched_human_comparison_ci.csv')
    for cohort, keep in [('all', np.ones(len(meta), bool)), ('exclude_12', ~meta.image_id.isin(excluded).to_numpy())]:
        cats = meta.loc[keep, 'category'].to_numpy(); n = len(cats)
        category_indices = [np.flatnonzero(cats == c) for c in CATS]
        boundaries = np.cumsum([0] + [len(ix) for ix in category_indices])
        for d in DURATIONS:
            a = tensors[d][keep]
            means = np.stack([a[ix].mean(axis=(0, 1)) for ix in category_indices])
            boots = np.empty((BOOT, 4, a.shape[-1])); allboot = np.empty((BOOT, a.shape[-1]))
            rng = np.random.default_rng(4242)
            for start in range(0, BOOT, 250):
                size = min(250, BOOT-start)
                ix = np.concatenate([rng.choice(g, size=(size, len(g))) for g in category_indices], axis=1)
                si = rng.integers(5, size=ix.shape)
                z = a[ix, si]
                allboot[start:start+size] = z.mean(axis=1)
                for c in range(4):
                    boots[start:start+size, c] = z[:, boundaries[c]:boundaries[c+1]].mean(axis=1)
            for j, method in enumerate(methods):
                for k, metric in enumerate(METRICS):
                    col = j*3+k
                    p = ci(allboot[:, col], a[:, :, col].mean())
                    g = ci(allboot[:, col]-allboot[:, k], (a[:, :, col]-a[:, :, k]).mean())
                    pooled.append(dict(cohort=cohort, duration=d, method=method, metric=metric, n=n, **p,
                                       mean_minus_human=g['mean'], delta_ci_low=g['ci_low'], delta_ci_high=g['ci_high']))
                    if cohort == 'all':
                        ref = original[(original.duration == d) & (original.model == method) & (original.metric == metric)].iloc[0]
                        reproduction = max(reproduction, *(abs(p[key]-ref[key]) for key in ['mean','ci_low','ci_high']),
                            abs(g['mean']-ref.mean_minus_human), abs(g['ci_low']-ref.delta_ci_low), abs(g['ci_high']-ref.delta_ci_high))
                    rr = pd.Series(means[:, col], index=CATS).rank(ascending=False)
                    for c, cat in enumerate(CATS):
                        common = dict(cohort=cohort, duration=d, method=method, metric=metric, category=cat, n=len(category_indices[c]))
                        summaries.append(dict(**common, **ci(boots[:, c, col], means[c, col])))
                        ranks.append(dict(**common, rank=float(rr[cat])))
                        if method != 'human_A':
                            human_gaps.append(dict(**common, **ci(boots[:, c, col]-boots[:, c, k], means[c, col]-means[c, k])))
                    for c, other in enumerate(CATS[:3]):
                        common = dict(cohort=cohort, duration=d, method=method, metric=metric,
                                      comparison=f'web_minus_{other}', n_web=len(category_indices[3]), n_other=len(category_indices[c]))
                        contrasts.append(dict(**common, **ci(boots[:, 3, col]-boots[:, c, col], means[3, col]-means[c, col])))
                        if method != 'human_A':
                            diff = (boots[:, 3, col]-boots[:, 3, k])-(boots[:, c, col]-boots[:, c, k])
                            point = (means[3, col]-means[3, k])-(means[c, col]-means[c, k])
                            interactions.append(dict(**common, **ci(diff, point)))
            print(f'category: {cohort} {d} complete', flush=True)
    assert reproduction < 1e-12, reproduction
    for name, records in [('category_summary_ci', summaries), ('category_model_minus_human', human_gaps),
                          ('web_category_contrasts', contrasts), ('web_gap_interactions', interactions),
                          ('category_ranks', ranks), ('pooled_reproduction', pooled)]:
        pd.DataFrame(records).to_csv(OUT / f'{name}.csv', index=False)
    return dict(full_v2_mean_and_interval_reproduction_max_abs_error=reproduction)


def consensus_features(meta, methods, tensor):
    """Feature columns begin with the three human metrics, then model same-B scores."""
    n = len(meta); pieces = [tensor]; relationships = []
    feature_names = [dict(target='same_B', method=m, metric=k) for m in methods for k in METRICS]
    for j, method in enumerate(methods[1:], 1):
        for k, metric in enumerate(METRICS):
            relationships.append(dict(target='same_B', method=method, human_metric='CC', score_metric=metric,
                                      human_feature=0, score_feature=j*3+k, definition='raw_IOC'))
            if k:
                relationships.append(dict(target='same_B', method=method, human_metric=metric, score_metric=metric,
                                          human_feature=k, score_feature=j*3+k, definition='matched_metric_IOC'))
    model = read('model_per_image.csv'); baselines = read('baselines_raw.csv')
    column = tensor.shape[-1]
    for method in methods[1:]:
        g = model[(model.duration == '7s') & (model.model == method)].set_index('image_id').loc[meta.image_id]
        assert (g.n_runs == 3).all()
        pieces.append(np.repeat(g[METRICS].to_numpy()[:, None, :], 5, axis=1))
        for k, metric in enumerate(METRICS):
            feature_names.append(dict(target='released_full', method=method, metric=metric))
            relationships.append(dict(target='released_full', method=method, human_metric='CC', score_metric=metric,
                                      human_feature=0, score_feature=column+k, definition='raw_IOC'))
        column += 3
    for method in ['mean_gt', 'mean_gt_cat']:
        g = baselines[(baselines.duration == '7s') & (baselines.baseline == method)].set_index('image_id').loc[meta.image_id]
        pieces.append(np.repeat(g[['CC']].to_numpy()[:, None, :], 5, axis=1))
        feature_names.append(dict(target='released_full', method=method, metric='CC'))
        relationships.append(dict(target='released_full', method=method, human_metric='CC', score_metric='CC',
                                  human_feature=0, score_feature=column, definition='raw_IOC'))
        column += 1
    features = np.concatenate(pieces, axis=2)
    assert features.shape == (n, 5, len(feature_names)) and np.isfinite(features).all()
    pd.DataFrame(feature_names).rename_axis('feature').reset_index().to_csv(OUT / 'consensus_feature_definitions.csv', index=False)
    pd.DataFrame(relationships).rename_axis('relationship').reset_index().to_csv(OUT / 'consensus_relationship_definitions.csv', index=False)
    means = features.mean(axis=1)
    long = []
    for col, f in enumerate(feature_names):
        long.append(pd.DataFrame(dict(image_id=meta.image_id, category=meta.category, target=f['target'], method=f['method'], metric=f['metric'], value=means[:, col])))
    pd.concat(long).to_csv(OUT / 'consensus_per_image.csv', index=False)
    return features, relationships, feature_names


def correlations(z, category_blocks, relationships):
    """Batch Pearson and within-category Pearson from actual feature arrays."""
    x = np.array([r['human_feature'] for r in relationships]); y = np.array([r['score_feature'] for r in relationships])
    def moments(v):
        n = v.shape[1]
        total = v.sum(axis=1)
        square = np.einsum('bnf,bnf->bf', v, v)
        products = np.matmul(v[:, :, :3].transpose(0, 2, 1), v)
        covariance = products[:, x, y] - total[:, x]*total[:, y]/n
        xx = square[:, x] - total[:, x]**2/n
        yy = square[:, y] - total[:, y]**2/n
        return covariance, xx, yy
    cov, xx, yy = moments(z)
    pooled = cov / np.sqrt(xx*yy)
    residual = [moments(z[:, g]) for g in category_blocks]
    cov, xx, yy = [sum(r[k] for r in residual) for k in range(3)]
    within = cov / np.sqrt(xx*yy)
    assert np.isfinite(pooled).all() and np.isfinite(within).all()
    return np.stack([pooled, within], axis=1)


def consensus_analysis(meta, features, relationships, names, excluded):
    outputs = []; split_rows = []; legacy = []; legacy_excluded = []; differences = []
    comparison_rows = []
    prior_relationship = {r['method']: i for i, r in enumerate(relationships) if r['target']=='released_full' and r['method'] in ['mean_gt','mean_gt_cat']}
    for cohort, keep in [('all', np.ones(len(meta), bool)), ('exclude_12', ~meta.image_id.isin(excluded).to_numpy())]:
        f = features[keep]; mu = f.mean(axis=1); cats = meta.loc[keep, 'category'].to_numpy(); n = len(cats)
        groups = [np.flatnonzero(cats == c) for c in CATS]
        boundaries = np.cumsum([0] + [len(g) for g in groups])
        blocks = [slice(boundaries[c], boundaries[c+1]) for c in range(4)]
        point = correlations(mu[None], groups, relationships)[0]
        fixed_split = np.stack([correlations(f[:, s][None], groups, relationships)[0] for s in range(5)])
        image_boot = np.empty((BOOT, 2, len(relationships)))
        split_boot = np.empty_like(image_boot)
        rng = np.random.default_rng(4243); started = time.monotonic()
        for start in range(0, BOOT, 50):
            size = min(50, BOOT-start)
            ix = np.concatenate([rng.choice(g, size=(size, len(g))) for g in groups], axis=1)
            si = rng.integers(5, size=(*ix.shape, 5))
            image_boot[start:start+size] = correlations(mu[ix], blocks, relationships)
            z = np.zeros((size, n, f.shape[-1]))
            for s in range(5): z += f[ix, si[:, :, s]]/5
            split_boot[start:start+size] = correlations(z, blocks, relationships)
            if (start+size) % 1000 == 0:
                print(f'consensus {cohort}: {start+size}/{BOOT}, {time.monotonic()-started:.1f}s', flush=True)
        for a, adjustment in enumerate(['pooled', 'within_category']):
            for j, relation in enumerate(relationships):
                common = dict(cohort=cohort, duration='7s', n=n, adjustment=adjustment, **relation)
                low, high = fixed_split[:, a, j].min(), fixed_split[:, a, j].max()
                for interval, boot in [('image', image_boot), ('finite_split_sensitivity', split_boot)]:
                    outputs.append(dict(**common, interval=interval, **ci(boot[:, a, j], point[a, j]),
                                        bootstrap_median=float(np.median(boot[:, a, j])),
                                        fixed_split_min=float(low), fixed_split_max=float(high)))
                for s in range(5):
                    split_rows.append(dict(**common, split=s, r=float(fixed_split[s, a, j])))
                if relation['target']=='released_full' and relation['method'] not in prior_relationship and relation['score_metric']=='CC':
                    for baseline, b in prior_relationship.items():
                        for interval, boot in [('image', image_boot), ('finite_split_sensitivity', split_boot)]:
                            differences.append(dict(cohort=cohort, duration='7s', n=n, adjustment=adjustment,
                                model=relation['method'], baseline=baseline, interval=interval,
                                **ci(boot[:, a, j]-boot[:, a, b], point[a, j]-point[a, b])))
        # Legacy Spearman-Brown rescaling: descriptive replication on a shared
        # valid subset, with no clipping, causal share, or lower-bound claim.
        good = mu[:, 0] > 0; rho = 2*mu[good, 0]/(1+mu[good, 0]); ids = meta.loc[keep, 'image_id'].to_numpy()
        for iid in ids[~good]: legacy_excluded.append(dict(cohort=cohort, image_id=iid, reason='nonpositive mean raw IOC; square-root reliability rescaling undefined'))
        for col, name in enumerate(names):
            if name['target']!='released_full' or name['metric']!='CC': continue
            x = mu[good, 0]; score = mu[good, col]; transformed = score/np.sqrt(rho)
            legacy.append(dict(cohort=cohort, method=name['method'], n=int(good.sum()), n_excluded=int((~good).sum()),
                before_r=float(np.corrcoef(x, score)[0, 1]), rescaled_r=float(np.corrcoef(x, transformed)[0, 1]),
                n_abs_rescaled_score_gt_1=int((abs(transformed)>1).sum()), min_rho=float(rho.min()), max_rescaled_score=float(transformed.max())))
        # Keep full bootstrap replicates for independent verification and exact
        # contrasts without recomputing any maps or accepting altered inputs.
        np.savez_compressed(OUT / f'consensus_bootstrap_{cohort}.npz', image=image_boot, finite_split=split_boot, point=point)
    for name, rows in [('consensus_correlations', outputs), ('consensus_fixed_split_correlations', split_rows),
                       ('consensus_model_minus_prior_r', differences), ('legacy_rescaling_descriptive', legacy),
                       ('legacy_rescaling_exclusions', legacy_excluded)]:
        pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False)
    # Explicitly document changes in interval classification after fixed deletion.
    for name, keys in [
        ('web_category_contrasts', ['duration','method','metric','comparison']),
        ('web_gap_interactions', ['duration','method','metric','comparison']),
        ('consensus_correlations', ['duration','target','method','human_metric','score_metric','definition','adjustment','interval'])]:
        frame = pd.read_csv(OUT / f'{name}.csv')
        pairs = frame[frame.cohort=='all'].merge(frame[frame.cohort=='exclude_12'], on=keys, suffixes=('_all','_exclude'), validate='one_to_one')
        changes = pairs[pairs.support_all != pairs.support_exclude]
        changes.to_csv(OUT / f'{name}_exclusion_interval_changes.csv', index=False)
        comparison_rows.append(dict(analysis=name, n_comparisons=len(pairs), n_interval_classification_changes=len(changes),
                                    max_absolute_point_change=float(abs(pairs.mean_all-pairs.mean_exclude).max())))
    pd.DataFrame(comparison_rows).to_csv(OUT / 'exclusion_summary.csv', index=False)
    return dict(n_consensus_relationships=len(relationships), n_consensus_summary_rows=len(outputs),
                bootstrap_samples=BOOT, n_cohorts=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['all', 'category', 'consensus'], default='all')
    args = parser.parse_args()
    meta, methods, tensors, excluded = prepare()
    verification = {}
    if args.phase in ['all', 'category']:
        verification.update(category_analysis(meta, methods, tensors, excluded))
        (OUT / 'category_verification.json').write_text(json.dumps(verification, indent=2)+'\n')
    if args.phase in ['all', 'consensus']:
        features, relationships, names = consensus_features(meta, methods, tensors['7s'])
        verification.update(consensus_analysis(meta, features, relationships, names, excluded))
        (OUT / 'analysis_verification.json').write_text(json.dumps(verification, indent=2)+'\n')
    print(json.dumps(verification, indent=2), flush=True)


if __name__ == '__main__':
    main()
