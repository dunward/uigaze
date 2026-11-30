"""Isolate kernel units in the original 30-image reconstruction validation.

This is a diagnostic, not the requested common-target human/model comparison.
It changes only sigma, keeping the original participant index, mapping, boundary
handling, weights and validation image selection fixed.
"""
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import results.revision.protocol_v1_sources.experiments.human_ceiling as hc
from src.data_loader import load_dataset
from src.metrics.evaluator import compute_cc


def main():
    index=pickle.loads((ROOT/'results/full/human_ceiling/fixation_index.pkl').read_bytes())
    samples={s.image_path.name:s for s in load_dataset(ROOT/'data','7s')}
    names=[m for m in index.groupby('MEDIA_NAME').participant.nunique().index if m in samples][:30]
    rows=[]
    for name in names:
        s=samples[name];gt=hc.load_gt(s.heatmap_path);h,w=gt.shape
        g=index[index.MEDIA_NAME==name]
        x,y=hc.to_image_coords(g.FPOGX.values,g.FPOGY.values,w,h,True)
        keep=(x>=-.02)&(x<=1.02)&(y>=-.02)&(y<=1.02)
        row=dict(image_id=s.image_id,category=s.category,width=w,height=h,
                 sigma_screen40_in_image_px=40/min(1920/w,1200/h))
        for label,sigma in [('legacy_image_px40',40),('screen_px40',row['sigma_screen40_in_image_px'])]:
            hc.SIGMA=sigma
            rec=hc.splat_map(np.clip(x[keep],0,1),np.clip(y[keep],0,1),g.FPOGD.values[keep],w,h)
            row[label]=compute_cc(rec,gt)
        rows.append(row)
        print(f'{len(rows)}/30 reconstruction images',flush=True)
    df=pd.DataFrame(rows)
    out=ROOT/'results/revision/prior_kernel'
    df.to_csv(out/'human_reconstruction_kernel_diagnostic.csv',index=False)
    old=pd.read_csv(ROOT/'results/full/human_ceiling/validation.csv')
    print('Previous validation:',old.to_dict('records'),flush=True)
    means=df[['legacy_image_px40','screen_px40']].mean().to_dict()
    print('Diagnostic means:',means,flush=True)
    (out/'human_reconstruction_kernel_summary.json').write_text(json.dumps(dict(
        n=30,means=means,paired_mean_change=means['screen_px40']-means['legacy_image_px40'],
        limitation='Original validation subset, not representative or an independent human-model comparison; only sigma changed.'),indent=2)+'\n')


if __name__=='__main__':main()
