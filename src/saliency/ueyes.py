"""Coordinate and time conventions from the public UEyes generation scripts."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.saliency.generator import map_from_pixels

DURATIONS = {'1s': 1.0, '3s': 3.0, '7s': None}


def load_fixation_index(log_dir: Path) -> pd.DataFrame:
    """Use BPOG validity and TIME, matching the released-map producer.

    The published 7s aggregation includes the whole media trial, while shorter
    maps select TIME <= 1 or 3. FPOGS is not substituted for TIME.
    """
    frames = []
    for path in sorted(log_dir.glob('*_fixations.csv')):
        df = pd.read_csv(path, usecols=lambda c: c.split('(')[0] in
                         ('MEDIA_NAME','TIME','FPOGD','BPOGX','BPOGY','BPOGV'))
        df.columns = [c.split('(')[0] for c in df.columns]
        df = df.dropna()
        df = df[df.BPOGV == 1].drop(columns='BPOGV')
        df['participant'] = path.name.split('_')[1].lower()
        frames.append(df)
    if not frames:
        raise ValueError(f'No fixation logs in {log_dir}')
    return pd.concat(frames, ignore_index=True)


def image_fixations(group, width, height):
    """Apply public UEyes letterboxing, strict bounds and integer placement."""
    scale = min(1920 / width, 1200 / height)
    sx, sy = 1920 / scale, 1200 / scale
    x = group.BPOGX.clip(lower=0).to_numpy() * sx - (sx-width)/2
    y = group.BPOGY.clip(lower=0).to_numpy() * sy - (sy-height)/2
    keep = (x > 0) & (x < width) & (y > 0) & (y < height)
    result = group.loc[keep, ['participant','TIME','FPOGD']].copy()
    result['px'], result['py'] = x[keep].astype(int), y[keep].astype(int)
    return result


def duration_fixations(group, duration):
    cutoff = DURATIONS[duration]
    return group if cutoff is None else group[group.TIME <= cutoff]


def human_map(group, width, height, *, backend='scipy'):
    return map_from_pixels(group.px.to_numpy(), group.py.to_numpy(),
                           group.FPOGD.to_numpy(), width, height, backend=backend)
