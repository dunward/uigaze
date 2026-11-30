"""Reviewable report and final consistency checks for the completed v2 run."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import PIL

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/revision/full_v2'


def main():
    s=pd.read_csv(OUT/'summary_matched_ci.csv')
    paired=pd.read_csv(OUT/'paired_model_minus_prior.csv')
    human=pd.read_csv(OUT/'matched_human_comparison_ci.csv')
    raw=pd.read_csv(OUT/'models_raw.csv',dtype={'image_id':str})
    baselines=pd.read_csv(OUT/'baselines_raw.csv',dtype={'image_id':str})
    reconstruction=pd.read_csv(OUT/'reconstruction_raw.csv',dtype={'image_id':str})
    meta=pd.read_csv(OUT/'matched_images.csv',dtype={'image_id':str})
    ids=meta.image_id.tolist()
    verification=json.loads((OUT/'verification.json').read_text())
    assert len(raw)==160305 and raw.image_id.nunique()==1980
    assert len(reconstruction)==5940
    for metric in ['CC','CC_partial_global','CC_partial_category']:
        assert raw[metric].between(-1-1e-10,1+1e-10).all(),metric
    for metric in ['AUC','SIM']:
        assert raw[metric].dropna().between(-1e-10,1+1e-10).all(),metric
    assert (raw.KL>=-1e-10).all()
    invalid=raw[raw.AUC.isna()][['image_id','duration']].drop_duplicates()
    assert set(invalid.itertuples(index=False,name=None))=={('00ee0c','1s'),('00ee0c','3s')}
    assert raw.NSS.isna().equals(raw.AUC.isna())
    uniform=baselines[baselines.baseline=='uniform']
    assert (uniform.AUC.dropna()==.5).all()
    assert (uniform.CC==0).all() and (uniform.NSS.dropna()==0).all()
    assert len(raw[['model','image_id','run']].drop_duplicates())==53435
    same=pd.read_csv(OUT/'model_per_image.csv',dtype={'image_id':str})
    old_new=[]
    legacy_error={}
    for duration in ['1s','3s','7s']:
        for model in sorted(raw.model.unique()):
            old=pd.read_csv(ROOT/f'results/full/{duration}/raw/{model}.csv',dtype={'image_id':str})
            old=old.groupby('image_id')[['CC','SIM','KL','NSS','AUC','CC_partial']].mean().loc[ids]
            new=same[(same.model==model)&(same.duration==duration)].set_index('image_id').loc[ids]
            for metric in ['CC','SIM','KL','NSS','AUC','CC_partial_global']:
                old_metric='CC_partial' if metric=='CC_partial_global' else metric
                valid=old[old_metric].notna()&new[metric].notna()
                old_new.append(dict(duration=duration,model=model,metric=metric,n=int(valid.sum()),
                    old_mean=float(old.loc[valid,old_metric].mean()),new_mean=float(new.loc[valid,metric].mean()),
                    new_minus_old=float((new.loc[valid,metric]-old.loc[valid,old_metric]).mean())))
        for name in baselines.baseline.unique():
            old=pd.read_csv(ROOT/f'results/full/baselines/{duration}/raw/{name}.csv',dtype={'image_id':str}).set_index('image_id')
            new=baselines[(baselines.duration==duration)&(baselines.baseline==name)].set_index('image_id')
            # Prior/chance construction is unchanged: only AUC was corrected.
            for metric in ['CC','SIM','KL','NSS']:
                diff=abs(new[metric]-old[metric]).dropna()
                error=float(diff.max())
                legacy_error[f'{duration}/{name}/{metric}']=error
                assert error<1e-9,(duration,name,metric,error)
    pd.DataFrame(old_new).to_csv(OUT/'matched_old_vs_new.csv',index=False)
    outliers=reconstruction[reconstruction.CC<.99].sort_values(['CC','image_id'])
    outliers.to_csv(OUT/'reconstruction_below_099.csv',index=False)
    original_30=pd.read_csv(ROOT/'results/revision/prior_kernel/human_source_convention_diagnostic.csv',dtype={'image_id':str})
    current_30=reconstruction[(reconstruction.duration=='7s')&reconstruction.image_id.isin(original_30.image_id)]
    assert len(current_30)==30
    def row(method,duration,metric):
        return s[(s.method==method)&(s.duration==duration)&(s.metric==metric)].iloc[0]
    def fmt(r):return f'{r["mean"]:.4f} [{r.ci_low:.4f}, {r.ci_high:.4f}], n={int(r.n)}'
    lines=[
        'UIGaze 전체 자료 재분석 — 지도 규칙 및 AUC 수정',
        '',
        '실행 범위',
        f'- 1,980 이미지, 9개 모델, 저장된 예측 53,435개, 1/3/7초 평가 160,305건.',
        f'- 세 실행이 모두 있는 모델 간 공통 이미지: {verification["n_common_complete_images"]}개.',
        f'- 모든 기간의 다섯 인간 분할과 모델 실행이 완비된 공통 이미지: {verification["n_common_human_images"]}개.',
        '- 결측 예측 25개는 새로 생성하지 않음. API 호출 및 추가 커밋 없음.',
        '- 00ee0c의 1/3초 fixation map은 비어 있어 NSS/AUC만 제외. 지도 지표는 유지.',
        '',
        '적용한 변경',
        '- 화면 기준 40px를 이미지 크기에 맞춰 환산; UEyes의 픽셀 배치·가중치·8비트 지도 규칙 적용.',
        '- 인간 지도는 BPOG 유효성·좌표, TIME 기준 누적 구간, FPOGD 가중치를 사용.',
        '- AUC는 동점에 0.5를 주는 exact rank ROC로 수정. 기존 nonfixated-pixel negatives 유지.',
        '- global/category prior 통제 결과를 별도 열로 구분.',
        '- 인간 A와 모델을 동일한 인간 B에 비교. 참가자 분할에 따른 변동을 별도 반영.',
        '',
        '주요 수치: 평균 [95% CI]',
    ]
    for duration in ['1s','3s','7s']:
        lines.append(f'\n{duration}, released target:')
        for method in ['gpt-5.4','mean_gt','mean_gt_cat']:
            for metric in ['CC','NSS','AUC']:
                lines.append(f'  {method} {metric}: {fmt(row(method,duration,metric))}')
        for metric in ['CC_partial_global','CC_partial_category']:
            lines.append(f'  gpt-5.4 {metric}: {fmt(row("gpt-5.4",duration,metric))}')
        ui=row('ui-tars-1.5',duration,'AUC')
        lines.append(f'  ui-tars-1.5 AUC: {fmt(ui)}')
    lines += ['', '7초: 모델별 지도/위치/통제 후 상관',
              s[(s.duration=='7s')&s.metric.isin(['CC','AUC','CC_partial_global','CC_partial_category'])]
                .pivot(index='method',columns='metric',values='mean').round(5).to_string(),
              '', 'GPT와 category prior의 paired 차이 (양수는 GPT가 큼; KL은 낮을수록 좋음)',
              paired[(paired.model=='gpt-5.4')&(paired.baseline=='mean_gt_cat')]
                [['duration','metric','mean','ci_low','ci_high','n']].round(6).to_string(index=False),
              '', '같은 인간 B를 대상으로 한 비교']
    lines.append(human[human.model.isin(['gpt-5.4','human_A'])]
        [['duration','model','metric','mean','ci_low','ci_high','mean_minus_human','delta_ci_low','delta_ci_high','n']]
        .round(6).to_string(index=False))
    lines += ['', '인간 지도 재구성 점검',
        f'- 기존 검증과 같은 30개, 7초: 과거 {original_30.legacy_image_px40.mean():.9f} -> 현재 {current_30.CC.mean():.9f}.',
        '- 아래 전체 1,980개 결과는 동일 30개 비교와 구분해서 해석해야 함:',
        reconstruction.groupby('duration').CC.agg(['mean','median','min','count']).round(9).to_string(),
        f'- CC<0.99인 조건 {len(outliers)}개, 해당 이미지 {outliers.image_id.nunique()}개. reconstruction_below_099.csv 참조.',
        '- 남은 차이의 원인을 모두 특정했다고 주장하지 않음. 공개 지도와의 비교는 보존하고,',
        '  인간/모델 간 직접 비교는 동일하게 재구성한 B를 사용해 평가 대상의 차이를 제거함.',
        '', '해석 범위',
        '- matched_old_vs_new.csv의 차이는 커널·픽셀 배치·양자화·AUC를 함께 바꾼 효과.',
        '  전체 변화량을 AUC 수정 하나의 효과로 해석하면 안 됨.',
        '- 이전의 below-chance/anti-predictive 문구는 새 AUC와 지표별 결과에 맞춰 수정해야 함.',
        '- Partial CC는 지정한 prior의 선형 성분을 통제한 상관. 모든 spatial bias 제거 또는',
        '  특정 인지 메커니즘 입증으로 해석하지 않음.',
        '- 기간 비교는 누적 1/3/7초 지도에 대한 정합도이며 독립적인 주의 단계 비교가 아님.',
        '- CI는 pointwise이며 다중비교 보정 구간이 아님. 모델의 세 실행을 이미지 내 평균함.',
        '- 인간 CI는 이미지·다섯 분할의 변동을 반영하지만 모든 가능한 참가자 분할을 열거한 것은 아님.',
        '- 인간 대비 상관의 비율을 사람의 주의를 몇 % 포착했다는 값으로 해석하지 않음.',
        '', '검증',
        '- 회귀 검증 9개 통과; 실제 지도 AUC를 독립 Mann-Whitney U 계산과 대조.',
        '- 네 UI 유형과 최대 이미지 전체 실행, 빈 fixation map, 적은 참가자 수/빈 인간 절반 사례 점검.',
        '- 모델 원시 결과 키 중복 없음, 예상 평가 수 일치, 유효 지표 범위 및 결측 위치 일치.',
        f'- 기존 baseline의 CC/SIM/KL/NSS 재현 최대 오차: {max(legacy_error.values()):.3g}.',
        '- 상수 지도 AUC=0.5 확인.',
        '', '주요 파일',
        'PROTOCOL.txt: 평가 및 표본 선택 규칙',
        'summary_matched_ci.csv: 전체 모델·기준선의 동일 이미지 집합 비교',
        'paired_model_minus_prior.csv: 모델과 prior의 paired 차이 및 신뢰구간',
        'matched_human_comparison_ci.csv: 동일 인간 B에 대한 모델·인간 비교',
        'matched_old_vs_new.csv: 동일 이미지 집합에서 기존/수정 수치 대조',
        'reconstruction_raw.csv / reconstruction_below_099.csv: 전체 재구성 및 잔여 차이',
        'missing_predictions.csv / human_comparison_exclusions.csv / excluded_raw.csv: 제외 내역',
        'manifest.json / verification.json: 출처와 검증 범위',
        '', '원고와 기존 제출본 결과는 이 단계에서 수정하지 않았음.',
    ]
    (OUT/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    verification['final_checks']=dict(metric_ranges=True,expected_missing_location_targets=invalid.to_dict('records'),
        uniform_auc_half=True,legacy_baseline_max_abs_error=max(legacy_error.values()),
        original_30_reconstruction_cc=float(current_30.CC.mean()),n_reconstruction_conditions_below_099=len(outliers),
        n_reconstruction_images_below_099=int(outliers.image_id.nunique()),regression_tests_passed=9)
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    manifest=json.loads((OUT/'manifest.json').read_text())
    manifest['software']['Pillow']=PIL.__version__
    manifest['report_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Completed final checks and REPORT.txt',flush=True)
    print(s[(s.duration=='7s')&s.method.isin(['gpt-5.4','ui-tars-1.5','mean_gt_cat'])]
        [['method','metric','mean','ci_low','ci_high','n']].round(6).to_string(index=False))
    print(reconstruction.groupby('duration').CC.agg(['mean','median','min','count']).to_string())


if __name__=='__main__':main()
