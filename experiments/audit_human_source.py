"""Compare public UEyes coordinate conventions on the original validation set.

Diagnostic only: follow BPOG validity, strict image boundaries, integer pixel
placement, and display-scaled sigma in the public UEyes generation scripts.
Compare weighted and unweighted aggregation because the downloaded-map
provenance has not independently established which was used.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data_loader import load_dataset
from experiments.baselines import load_map
from src.metrics.evaluator import compute_cc


def main():
    out=ROOT/'results/revision/prior_kernel'
    previous=pd.read_csv(out/'human_reconstruction_kernel_diagnostic.csv',dtype={'image_id':str})
    dataset={s.image_id:s for s in load_dataset(ROOT/'data','7s')}
    names={dataset[i].image_path.name for i in previous.image_id}
    frames=[]
    for p in sorted((ROOT/'data/eyetracker_logs').glob('*_fixations.csv')):
        df=pd.read_csv(p,usecols=lambda c:c.split('(')[0] in ['MEDIA_NAME','TIME','FPOGD','BPOGV','BPOGX','BPOGY'])
        df.columns=[c.split('(')[0] for c in df.columns]
        frames.append(df[df.MEDIA_NAME.isin(names)])
    raw=pd.concat(frames,ignore_index=True)
    rows=[]
    for iid in previous.image_id:
        s=dataset[iid]; gt=load_map(s.heatmap_path);h,w=gt.shape
        g=raw[raw.MEDIA_NAME==s.image_path.name].dropna()
        g=g[g.BPOGV==1]
        scale=min(1920/w,1200/h)
        sx,sy=1920/scale,1200/scale
        x=g.BPOGX.clip(lower=0).to_numpy()*sx-(sx-w)/2
        y=g.BPOGY.clip(lower=0).to_numpy()*sy-(sy-h)/2
        keep=(x>0)&(x<w)&(y>0)&(y<h)
        row=dict(image_id=iid,category=s.category,n_bpog_rows=int(keep.sum()),sigma_image_px=40/scale)
        for label,weights in [('official_weighted',g.FPOGD.to_numpy()),('official_unweighted',np.ones(len(g)))]:
            # Public implementation uses an x/y canvas then transposes on save.
            canvas=np.zeros((w,h),dtype=float)
            np.add.at(canvas,(x[keep].astype(int),y[keep].astype(int)),weights[keep])
            m=gaussian_filter(canvas,sigma=[40/scale,40/scale])
            quantized=(255*m/m.max()).astype(np.uint8).T.astype(float)
            row[label]=compute_cc(quantized,gt)
        rows.append(row)
        print(f'{len(rows)}/30 source-convention images',flush=True)
    df=previous.merge(pd.DataFrame(rows),on=['image_id','category'],validate='one_to_one')
    df.to_csv(out/'human_source_convention_diagnostic.csv',index=False)
    print(df[['legacy_image_px40','screen_px40','official_weighted','official_unweighted']].mean().to_dict(),flush=True)


if __name__=='__main__':main()
