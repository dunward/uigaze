"""Recreate the revision tables and figures from the frozen reviewer supplement.

Run `python experiments/build_revision_assets.py OUTPUT` in a checkout with
the external UEyes dataset under data/. The quantitative tables are read from
chi2027-resubmission/upload/04-supplement.zip. The qualitative examples also
use the repository's retained predictions, prior map and entropy statistics.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.saliency.generator import generate_saliency_map
from experiments.baselines import load_map,load_fixmap
from src.metrics.evaluator import evaluate_all
import experiments.reanalyze_full as rev

SUPPLEMENT = ROOT / 'chi2027-resubmission/upload/04-supplement.zip'
LABELS={'gpt-5.4':'GPT-5.4','gpt-5.4-mini':'GPT-5.4-mini','claude-opus-4.6':'Claude Opus 4.6',
 'claude-sonnet-4.6':'Claude Sonnet 4.6','gemini-3.1-pro':'Gemini 3.1 Pro','gemini-3.1-flash-lite':'Gemini Flash Lite',
 'qwen-3.5-plus':'Qwen 3.5 Plus','qwen-3.5-flash':'Qwen 3.5 Flash','ui-tars-1.5':'UI-TARS 1.5',
 'mean_gt':'Global prior','mean_gt_cat':'Category prior','center_g35':r'Center ($\sigma=0.35\min(H,W)$)',
 'noise':'Uniform random noise','uniform':'Constant uniform','human_A':'Human A'}
MODELS=['gpt-5.4','gemini-3.1-pro','gemini-3.1-flash-lite','qwen-3.5-plus','qwen-3.5-flash',
 'claude-opus-4.6','claude-sonnet-4.6','gpt-5.4-mini','ui-tars-1.5']
METRICS=['CC','CC_partial_category','SIM','KL','NSS','AUC']
HL={'gpt-5.4':'#2463b5','gemini-3.1-flash-lite':'#bf5b12','ui-tars-1.5':'#188477','human_A':'#202020'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})


def read(archive, name):
    member = 'results/revision/' + name
    with archive.open(member) as stream:
        data = pd.read_csv(stream, dtype={'image_id': str})
    data.attrs['source'] = member
    return data


def select(d,**filters):
    s=d
    for k,v in filters.items():s=s[s[k]==v]
    assert len(s)==1,(d.attrs.get('source'),filters,len(s))
    return s.iloc[0]
def num(v,signed=False):
    if abs(float(v))<.0005:v=0.
    return f'{v:+.3f}' if signed else f'{v:.3f}'
def cell(d,filters,fields=('mean','ci_low','ci_high'),signed=False):
    r=select(d,**filters);values=[float(r[k]) for k in fields]
    return r'\numci{'+num(values[0],signed)+'}{'+num(values[1],signed)+'}{'+num(values[2],signed)+'}'
def table(table_dir,name,caption,label,heads,rows,align=None,size='small'):
    align=align or 'l'+'c'*(len(heads)-1)
    text='\\begin{table}[tbp]\n\\centering\n\\caption{'+caption+'}\n\\label{'+label+'}\n'
    text+='\\'+size+'\n\\setlength{\\tabcolsep}{3pt}\n\\renewcommand{\\arraystretch}{1.12}\n'
    text+='\\begin{tabular}{@{}'+align+'@{}}\n\\toprule\n'+' & '.join(heads)+r' \\'+'\n\\midrule\n'
    text+='\n'.join(' & '.join(r)+r' \\' for r in rows)+'\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    (table_dir/f'{name}.tex').write_text(text)


def tables(archive, table_dir):
    full=read(archive,'full_v2/summary_matched_ci.csv');prior=read(archive,'full_v2/paired_model_minus_prior.csv')
    human=read(archive,'full_v2/matched_human_comparison_ci.csv');cat=read(archive,'category_consensus_v2/category_summary_ci.csv')
    abl=read(archive,'ablation_v2/summary_ci.csv');effect=read(archive,'ablation_v2/paired_prompt_differences.csv')
    cons=read(archive,'category_consensus_v2/consensus_correlations.csv');scale=read(archive,'parser_time_v2/summary_ci.csv');delta=read(archive,'parser_time_v2/paired_differences.csv')
    kernel=read(archive,'robustness_v2/kernel/summary_ci.csv');kd=read(archive,'robustness_v2/kernel/paired_model_minus_prior.csv')
    with archive.open('results/revision/reproducibility_v2/request_configuration.json') as stream:
        config = json.load(stream)['current_and_august']['model_ids']
    rows=[[LABELS[m],r'\nolinkurl{'+config[m]+'}', 'Aug. 2026' if m.startswith('gemini') or m=='ui-tars-1.5' else 'Apr. 2026'] for m in MODELS]
    table(table_dir,'models','Configured identifiers and collection period of the final full-study predictions. Dates encoded in identifiers do not establish an immutable serving backend.','tab:models', ['Model','Configured API identifier','Final collection'],rows,align=r'p{.23\linewidth}p{.59\linewidth}p{.12\linewidth}')
    rows=[]
    for m in ['mean_gt','mean_gt_cat','center_g35','uniform','noise']+MODELS:
        rows.append([LABELS[m]]+[cell(full,dict(duration='7s',method=m,metric=k)) if k!='CC_partial_category' or m in MODELS else '---' for k in METRICS])
    table(table_dir,'overall','Released-target alignment at 7s on 1,965 common images; mean and pointwise 95\\% interval. Runs are averaged within image. Models are ordered by mean category-controlled CC; this ordering is descriptive. The human comparison uses a different target and is reported separately in Table~\\ref{tab:human}.','tab:overall',[r'Method',r'CC $\uparrow$',r'$\mathrm{CC}_{\rm partial,cat}\uparrow$',r'SIM $\uparrow$',r'KL $\downarrow$',r'NSS $\uparrow$',r'AUC $\uparrow$'],rows,size='footnotesize')
    rows=[[k]+[cell(prior,dict(duration='7s',model='gpt-5.4',baseline=p,metric=k),signed=True) for p in ['mean_gt','mean_gt_cat']] for k in ['CC','SIM','KL','NSS','AUC']]
    table(table_dir,'prior','GPT-5.4 minus each empirical prior at 7s (1,965 paired images). Pointwise 95\\% intervals; positive favors the model except for KL, where lower is better.','tab:prior',['Metric','Minus global prior','Minus category prior'],rows)
    rows=[]
    for m in ['human_A']+MODELS:
        rows.append([LABELS[m]]+[cell(human,dict(duration='7s',model=m,metric=k)) for k in ['CC','CC_partial_category']]+[cell(human,dict(duration='7s',model=m,metric='CC_partial_category'),fields=('mean_minus_human','delta_ci_low','delta_ci_high'),signed=True) if m!='human_A' else '---'])
    table(table_dir,'human','Human A and models evaluated against the same held-out human half B at 7s (1,942 images). Mean and nested image/split 95\\% interval; the final column is the paired difference in category-controlled CC.','tab:human',['Predictor',r'CC',r'$\mathrm{CC}_{\rm partial,cat}$',r'Model $-$ human A'],rows)
    rows=[[LABELS[m]]+[cell(full,dict(duration=d,method=m,metric='CC_partial_category')) for d in ['1s','3s','7s']] for m in MODELS]
    table(table_dir,'duration','Category-controlled alignment with cumulative released maps on the same 1,965 images. The same prediction is evaluated at all three durations; values are means and image-bootstrap 95\\% intervals.','tab:duration',['Model','1s','3s','7s'],rows)
    rows=[[LABELS[m]]+[cell(cat,dict(cohort='all',duration='7s',method=m,metric='CC_partial_category',category=c)) for c in ['desktop','mobile','poster','web']] for m in ['human_A']+MODELS]
    table(table_dir,'category','Category-controlled CC at 7s with matched human-B targets. Counts: desktop 487, mobile 481, poster 487, web 487. Means and nested image/split 95\\% intervals; all predictors use the same images and participant splits.','tab:category',['Predictor','Desktop','Mobile','Poster','Web'],rows,size='footnotesize')
    rows=[]
    for m in ['gpt-5.4','claude-opus-4.6']:
        for v in ['base','first1s','free_n']:
            rows.append([LABELS[m],r'\texttt{'+v.replace('_',r'\_')+'}']+[cell(abl,dict(model=m,variant=v,duration=d,metric='CC_partial_category')) for d in ['1s','3s','7s']])
    table(table_dir,'ablation','Model-specific prompt ablation: category-controlled CC, mean and 95\\% interval, on 200 matched images per model. Each prompt condition has one retained response per image.','tab:ablation',['Model','Prompt','1s','3s','7s'],rows)
    rows=[]
    for m in ['gpt-5.4','claude-opus-4.6']:
        for v in ['first1s','free_n']:
            rows.append([LABELS[m],r'\texttt{'+v.replace('_',r'\_')+r'} $-$ base']+[cell(effect,dict(model=m,variant=v,reference='base',duration=d,metric='CC_partial_category'),signed=True) for d in ['1s','3s','7s']])
    table(table_dir,'ablation_effects','Paired prompt differences in category-controlled CC (200 images per model). Intervals are pointwise 95\\%; overlapping zero is not evidence of equivalence.','tab:ablationeffects',['Model','Contrast','1s','3s','7s'],rows,size='footnotesize')
    rows=[]
    for m in MODELS:
        f=dict(cohort='all',duration='7s',target='same_B',method=m,human_metric='CC',definition='raw_IOC',interval='image')
        rows.append([LABELS[m],cell(cons,dict(f,score_metric='CC',adjustment='pooled')),cell(cons,dict(f,score_metric='CC_partial_category',adjustment='pooled')),cell(cons,dict(f,score_metric='CC_partial_category',adjustment='within_category'))])
    table(table_dir,'consensus','Image-level Pearson correlations between human inter-observer CC and model alignment at 7s (1,942 images; mean across five splits). Both use the same B targets. The final column removes category means from both variables. Pointwise image-bootstrap 95\\% intervals.','tab:consensus',['Model',r'$r$ with CC',r'$r$ with $\mathrm{CC}_{\rm partial,cat}$','After category adjustment'],rows)
    rows=[]
    for m in ['gemini-3.1-flash-lite','gemini-3.1-pro','ui-tars-1.5']:
        f=dict(model=m,cohort='complete_three_runs',duration='7s',metric='CC')
        vals=[num(select(scale,**dict(f,condition=c))['mean']) for c in ['apr_clamped','aug_clamped','aug_corrected']]
        rows.append([LABELS[m]]+vals+[cell(delta,dict(f,contrast=c),signed=True) for c in ['parser_same_response','collection_period_clamp_fixed']])
    table(table_dir,'scale','CC at 7s for retained April clamped predictions and two processing conditions on the same August responses. August clamping uses the valid-point filter of the original comparison code. Differences have paired image-bootstrap 95\\% intervals; 1,980 images per Gemini model and 1,967 for UI-TARS. Collection differences do not identify a causal time effect.','tab:scale',['Model',r'\shortstack{April\\clamp}',r'\shortstack{August\\clamp}',r'\shortstack{August\\corrected}',r'\shortstack{Corrected $-$ clamp\\same August response}',r'\shortstack{August $-$ April\\clamped}'],rows,size='footnotesize')
    rows=[]
    for unit in ['display_px','image_px']:
        for width in [20,40,60]:
            f=dict(cohort='all_199',duration='7s',unit=unit,width=width)
            rows.append(['Display' if unit=='display_px' else 'Image',str(width),cell(kernel,dict(f,method='gpt-5.4',metric='CC')),cell(kd,dict(f,model='gpt-5.4',baseline='mean_gt_cat',metric='CC'),signed=True),cell(kernel,dict(f,method='gpt-5.4',metric='CC_partial_category'))])
    table(table_dir,'sigma','GPT-5.4 kernel sensitivity at 7s on 199 common run-1 images. The category prior is fixed (CC 0.414). Mean scores and paired model-minus-prior differences have pointwise 95\\% intervals. Display pixels are the primary unit; image pixels document the alternative unit convention.','tab:sigma',['Unit',r'$\sigma$',r'CC',r'CC $-$ category prior',r'$\mathrm{CC}_{\rm partial,cat}$'],rows,size='footnotesize')
    rows=[]
    for m in ['gemini-3.1-flash-lite','gemini-3.1-pro','ui-tars-1.5']:
        f=dict(model=m,cohort='complete_three_runs',duration='7s',metric='CC_partial_category')
        rows.append([LABELS[m],cell(scale,dict(f,condition='aug_corrected')),cell(scale,dict(f,condition='aug_alternative')),cell(delta,dict(f,contrast='alternative_minus_clamped'),signed=True)])
    table(table_dir,'scale_alt','Category-controlled CC under the chosen and alternative coordinate divisors, with the alternative minus filtered-clamp difference. Same August responses, three-run-complete images, 7s target; means and pointwise 95\\% intervals.','tab:scalealt',['Model','Chosen','Alternative',r'Alternative $-$ clamp'],rows)
    rows=[[LABELS[m],cell(full,dict(method=m,duration='7s',metric='CC_partial_global')),cell(full,dict(method=m,duration='7s',metric='CC_partial_category'))] for m in MODELS]
    table(table_dir,'global_partial','Released-target partial CC at 7s under global and category priors (1,965 images). Both priors exclude the current image and use the same cumulative duration.','tab:globalpartial',['Model','Global prior control','Category prior control'],rows)
    return full,human,cat


def savefig(figure_dir, fig, name):
    fig.savefig(figure_dir/f'{name}.pdf',bbox_inches='tight',metadata={'Creator':'UIGaze revision figures','Author':''})
    plt.close(fig)


def figures(archive, figure_dir, full, human, cat):
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.8),layout='constrained')
    for j,(df,key,methods,title) in enumerate([(full,'method',MODELS,'Released full-pool target (n = 1,965)'),(human,'model',MODELS+['human_A'],'Matched human-B target (n = 1,942)')]):
        ax=axes[j]
        for m in methods:
            rows=[select(df,**{key:m,'duration':d,'metric':'CC_partial_category'}) for d in ['1s','3s','7s']]
            yy=np.array([r['mean'] for r in rows]);color=HL.get(m,'#bbbbbb');highlight=m in HL
            ax.plot([1,3,7],yy,'o-',color=color,lw=1.5 if highlight else .7,ms=3 if highlight else 1.8,zorder=3 if highlight else 1,label=LABELS[m] if highlight else None)
            if highlight:ax.fill_between([1,3,7],[r.ci_low for r in rows],[r.ci_high for r in rows],color=color,alpha=.12,lw=0)
        ax.set_xticks([1,3,7]);ax.set_xlabel('Cumulative viewing time (s)');ax.set_title(title,fontsize=8);ax.grid(alpha=.15);ax.set_ylim(0,.55)
    axes[0].set_ylabel('Category-prior-controlled CC');axes[1].legend(fontsize=6.4,loc='upper left',frameon=False)
    savefig(figure_dir,fig,'fig_duration_cc')
    methods=['human_A']+MODELS;fig,axes=plt.subplots(1,4,figsize=(7.2,3.6),sharey=True,layout='constrained')
    for ax,c in zip(axes,['desktop','mobile','poster','web']):
        for i,m in enumerate(methods):
            r=select(cat,cohort='all',duration='7s',method=m,metric='CC_partial_category',category=c)
            ax.errorbar(r['mean'],i,xerr=[[r['mean']-r.ci_low],[r.ci_high-r['mean']]],fmt='o',color=HL.get(m,'#707070'),ms=3,capsize=2,lw=.8)
        ax.set_title(c.capitalize(),fontsize=9);ax.set_xlim(0,.63);ax.set_xticks([0,.2,.4,.6]);ax.grid(axis='x',alpha=.15)
    axes[0].set_yticks(range(len(methods)),[LABELS[m] for m in methods],fontsize=7);axes[0].invert_yaxis()
    fig.supxlabel('Category-prior-controlled CC against matched human-B targets (7s)',fontsize=9)
    savefig(figure_dir,fig,'fig_category_cc')
    df=read(archive,'parser_time_v2/summary_ci.csv');names=['gemini-3.1-flash-lite','gemini-3.1-pro','ui-tars-1.5']
    fig,ax=plt.subplots(figsize=(7,2.5),layout='constrained')
    for j,(condition,label,color) in enumerate([('apr_clamped','April clamped','#aaaaaa'),('aug_clamped','August filtered clamp','#dba365'),('aug_corrected','August scale-aware','#2463b5')]):
        s=[select(df,model=m,cohort='complete_three_runs',duration='7s',condition=condition,metric='CC') for m in names]
        vals=np.array([r['mean'] for r in s]);ax.errorbar(vals,np.arange(3)+(j-1)*.2,xerr=np.array([[r['mean']-r.ci_low for r in s],[r.ci_high-r['mean'] for r in s]]),fmt='o',color=color,label=label,ms=4,capsize=2)
    ax.set_yticks(range(3),[LABELS[m] for m in names]);ax.invert_yaxis();ax.set_xlabel('CC at 7s (mean and 95% interval)');ax.set_xlim(0,.4);ax.grid(axis='x',alpha=.15);ax.legend(loc='lower right',fontsize=7,frameon=False)
    savefig(figure_dir,fig,'fig_scale_artifact')


def qualitative(archive, figure_dir):
    raw=read(archive,'full_v2/models_raw.csv');ids=set(read(archive,'full_v2/matched_images.csv').image_id)
    stats=ROOT/'results/full/baselines/7s/gt_stats.csv'
    entropy=pd.read_csv(stats,dtype={'image_id':str}).set_index('image_id');threshold=float(entropy.loc[sorted(ids)].gt_entropy_norm.median())
    candidates=raw[(raw.model=='gpt-5.4')&(raw.run==1)&(raw.duration=='7s')&raw.image_id.isin(ids)].copy()
    candidates=candidates[candidates.image_id.map(entropy.gt_entropy_norm)>=threshold].sort_values(['CC_partial_category','image_id'])
    examples=[('Higher alignment',candidates.iloc[-1]),('Lower alignment',candidates.iloc[0])]
    meta=pd.read_csv(ROOT/'data/image_types.csv',sep=';');meta['image_id']=meta['Image Name'].map(lambda s:Path(s).stem);meta=meta.set_index('image_id')
    with np.load(ROOT/'results/full/baselines/7s/gt_priors.npz') as z:rev._PRIORS['7s']={k:z[k] for k in z.files}
    fig,axes=plt.subplots(2,3,figsize=(7,5.8),layout='constrained')
    for row,(label,r) in enumerate(examples):
        name=meta.loc[r.image_id,'Image Name'];ip=ROOT/'data/images'/name;pp=ROOT/f'results/full/predictions/gpt-5.4/{r.image_id}_run01.json'
        hp=ROOT/'data/saliency_maps/heatmaps_7s'/name;fp=ROOT/'data/saliency_maps/fixmaps_7s'/name
        im=np.array(Image.open(ip).convert('RGB'));gt=load_map(hp);h,w=gt.shape
        points=[SimpleNamespace(**p) for p in json.loads(pp.read_text())];pred=generate_saliency_map(points,w,h,backend='sparse')
        direct=evaluate_all(pred,gt,load_fixmap(fp),rev.priors_for(gt,r.category,'7s')['category'])
        assert abs(direct['CC']-r.CC)<1e-10 and abs(direct['CC_partial']-r.CC_partial_category)<1e-10
        prob=gt/gt.sum();positive=prob>0;hn=float(-(prob[positive]*np.log2(prob[positive])).sum()/np.log2(gt.size))
        assert abs(hn-entropy.loc[r.image_id,'gt_entropy_norm'])<1e-7
        for col,a in enumerate([im,pred,gt]):
            ax=axes[row,col];ax.imshow(a,cmap=None if col==0 else 'magma',vmin=None if col==0 else 0,vmax=None if col==0 else 1,interpolation='nearest');ax.axis('off')
            if row==0:ax.set_title(['UI screenshot','VLM prediction','Human 7s map'][col],fontsize=9)
        axes[row,0].text(0,-.03,f'{label}: {r.category}, {r.image_id}',transform=axes[row,0].transAxes,va='top',fontsize=7)
        axes[row,1].text(0,-.03,f'CC = {r.CC:.3f}; partial CC = {r.CC_partial_category:.3f}',transform=axes[row,1].transAxes,va='top',fontsize=7)
    savefig(figure_dir, fig, 'fig_qualitative')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Directory for the generated tables/ and figures/')
    args = parser.parse_args()
    table_dir = args.output / 'tables'
    figure_dir = args.output / 'figures'
    for directory in (table_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)
    with ZipFile(SUPPLEMENT) as archive:
        full, human, category = tables(archive, table_dir)
        figures(archive, figure_dir, full, human, category)
        qualitative(archive, figure_dir)


if __name__ == '__main__':
    main()
