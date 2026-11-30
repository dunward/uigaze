"""Regression checks for the revised map and AUC definitions."""
from pathlib import Path
import json
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import mannwhitneyu

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.saliency.generator import image_sigma, map_from_pixels, generate_saliency_map
from src.saliency.ueyes import image_fixations, duration_fixations
from src.metrics.evaluator import compute_auc


class RevisionProtocolTests(unittest.TestCase):
    def test_display_pixel_conversion(self):
        self.assertEqual(image_sigma(1920,1200),40)
        self.assertEqual(image_sigma(960,600),20)
        self.assertEqual(image_sigma(1080,1920),64)

    def test_public_ueyes_splat_and_quantization(self):
        px=np.array([0,5,5,11,12]);py=np.array([0,3,3,7,8]);wt=np.array([.4,1,.3,.2,.8])
        canvas=np.zeros((13,9))
        for x,y,w in zip(px,py,wt):canvas[x,y]+=w
        ref=gaussian_filter(canvas,[2,2]);ref=(255*ref/ref.max()).astype(np.uint8).T/255.
        actual=map_from_pixels(px,py,wt,13,9,sigma_image=2)
        np.testing.assert_array_equal(actual,ref)

    def test_sparse_separable_matches_reference(self):
        rng=np.random.default_rng(42)
        for w,h,sigma in [(13,9,2.),(64,97,4.),(192,120,4.),(100,200,6.6666666667)]:
            px=np.r_[0,w-1,rng.integers(w,size=40)]
            py=np.r_[0,h-1,rng.integers(h,size=40)]
            wt=rng.random(len(px))
            a=map_from_pixels(px,py,wt,w,h,sigma_image=sigma,quantize=False)
            b=map_from_pixels(px,py,wt,w,h,sigma_image=sigma,quantize=False,backend='sparse')
            np.testing.assert_allclose(a,b,atol=2e-15,rtol=2e-14)
            np.testing.assert_array_equal((a*255).astype('uint8'),(b*255).astype('uint8'))

    def test_model_edges_and_pixel_placement(self):
        pts=[SimpleNamespace(x=0.,y=0.,intensity=1.),SimpleNamespace(x=1.,y=1.,intensity=.7),
             SimpleNamespace(x=.5,y=.5,intensity=.3)]
        actual=generate_saliency_map(pts,width=20,height=12)
        ref=map_from_pixels([0,19,10],[0,11,6],[1,.7,.3],20,12)
        np.testing.assert_array_equal(actual,ref)

    def test_auc_ties_and_exact_roc(self):
        mask=np.array([[1,1,0,0]],dtype=bool)
        for values,expected in [([1,1,1,1],.5),([3,3,1,1],1.),([0,0,3,3],0.),([1,2,2,3],.125)]:
            for dtype in [np.uint8,np.float64]:
                pred=np.array([values],dtype=dtype)
                self.assertEqual(compute_auc(pred,mask),expected)
                self.assertEqual(compute_auc(pred,mask)+compute_auc(-pred.astype(float),mask),1.)

    def test_real_prediction_auc_against_independent_ranks(self):
        from experiments.baselines import load_fixmap
        iid='00f742'
        from src.data_loader import load_dataset
        s=next(s for s in load_dataset(ROOT/'data','7s') if s.image_id==iid)
        from PIL import Image
        with Image.open(s.heatmap_path) as im:w,h=im.size
        pts=[SimpleNamespace(**p) for p in json.loads((ROOT/f'results/full/predictions/ui-tars-1.5/{iid}_run01.json').read_text())]
        q=np.rint(255*generate_saliency_map(pts,w,h,backend='sparse')).astype(np.uint8)
        fix=load_fixmap(ROOT/'data/saliency_maps/fixmaps_7s'/s.image_path.name)>0
        expected=mannwhitneyu(q[fix],q[~fix],method='asymptotic').statistic/(fix.sum()*(~fix).sum())
        self.assertAlmostEqual(compute_auc(q,fix),expected,places=14)
        self.assertAlmostEqual(compute_auc(q/255.,fix),expected,places=14)

    def test_human_validity_boundaries_and_cumulative_time(self):
        import pandas as pd
        g=pd.DataFrame(dict(BPOGX=[0,.5,.5,1],BPOGY=[.5,.5,.5,.5],
                            TIME=[.2,1.,1.01,2.],FPOGD=[1.,1.,1.,1.],participant=['p']*4))
        valid=image_fixations(g,1920,1200)
        self.assertEqual(len(valid),2)
        self.assertEqual(len(duration_fixations(valid,'1s')),1)
        self.assertEqual(len(duration_fixations(valid,'3s')),2)
        self.assertEqual(len(duration_fixations(valid,'7s')),2)

    def test_cached_evaluation_matches_independent_public_functions(self):
        from experiments.reanalyze_full import Target,Prediction
        from src.metrics.evaluator import evaluate_all,compute_cc_partial
        rng=np.random.default_rng(42)
        gt=rng.random((83,127));fix=rng.random(gt.shape)<.04
        priors={'global':rng.random(gt.shape),'category':rng.random(gt.shape)}
        target=Target(gt,fix,priors)
        for pred in [rng.integers(256,size=gt.shape,dtype=np.uint8),np.full(gt.shape,0,dtype=np.uint8),rng.random(gt.shape)]:
            row,_=target.evaluate(Prediction(pred))
            normalized=pred/255. if pred.dtype==np.uint8 else pred
            reference=evaluate_all(normalized,gt,fix,priors['global'])
            for metric in ['CC','SIM','KL','NSS','AUC']:self.assertAlmostEqual(row[metric],reference[metric],places=12)
            self.assertAlmostEqual(row['CC_partial_global'],reference['CC_partial'],places=12)
            self.assertAlmostEqual(row['CC_partial_category'],compute_cc_partial(normalized,gt,priors['category']),places=12)

    def test_empty_released_fixmap_keeps_distribution_metrics(self):
        # Observed in UEyes 00ee0c at 1s/3s: the file exists but has no fixations.
        from experiments.reanalyze_full import Target,Prediction
        gt=np.eye(8);fix=np.zeros_like(gt,dtype=bool)
        row,_=Target(gt,fix,{'global':np.flipud(gt),'category':gt}).evaluate(Prediction(gt))
        self.assertAlmostEqual(row['CC'],1.)
        self.assertIsNone(row['AUC'])
        self.assertIsNone(row['NSS'])


if __name__=='__main__':unittest.main()
