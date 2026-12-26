#!/usr/bin/env python3
"""Recreate supplementary Phase 3 summaries from saved per-series errors.

Does not refit FGAN or ResidualMLP. Required inputs are the outer result CSV,
internal validation CSV, M3 cohort JSON, and verified statistical baseline CSV.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

MAP = {
    "real_only": "ResidualMLP: Real-only",
    "real_plus_fgan_alpha_0.25": "ResidualMLP: Real+FGAN (0.25)",
    "real_plus_mbb_alpha_0.25": "ResidualMLP: Real+MBB (0.25)",
}

def holm(pvals):
    p=np.asarray(pvals,float); order=np.argsort(p); out=np.empty(len(p)); running=0.0
    for rank,idx in enumerate(order):
        running=max(running,min(1.0,(len(p)-rank)*p[idx])); out[idx]=running
    return out

def paired(d, seed, reps):
    d=np.asarray(d,float); d=d[np.isfinite(d)]
    rng=np.random.default_rng(seed)
    samples=rng.choice(d,size=(reps,len(d)),replace=True).mean(axis=1)
    return {
      "n_series":len(d), "mean_delta_MASE":float(d.mean()),
      "median_delta_MASE":float(np.median(d)), "win_rate_first_lower_MASE":float(np.mean(d<0)),
      "bootstrap_CI95_low":float(np.quantile(samples,.025)),
      "bootstrap_CI95_high":float(np.quantile(samples,.975)),
      "wilcoxon_p_raw":float(wilcoxon(d,zero_method="wilcox",alternative="two-sided",method="auto").pvalue)
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--outer',default='analysis/input_data/final_per_series.csv')
    ap.add_argument('--validation',default='analysis/input_data/validation_per_series.csv')
    ap.add_argument('--cohort',default='analysis/input_data/m3_monthly_short_cohort.json')
    ap.add_argument('--baselines',default='analysis/phase3_statistical_baselines_per_series_verified.csv')
    ap.add_argument('--out',default='analysis/reproduced')
    ap.add_argument('--bootstrap-reps',type=int,default=30000)
    a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    base=pd.read_csv(a.baselines)
    outer=pd.read_csv(a.outer); outer=outer[outer.seed.astype(str)!='baseline'].copy()
    outer['seed']=pd.to_numeric(outer.seed); outer['series_id']=outer.series_id.astype(str)
    learned=outer.groupby(['series_id','arm'],as_index=False).agg(MASE=('MASE','mean'),sMAPE=('sMAPE','mean'))
    learned=learned[learned.arm.isin(MAP)].copy(); learned['model']=learned.arm.map(MAP)
    mlp=learned[['series_id','model','MASE','sMAPE']]
    all_df=pd.concat([base[['series_id','model','MASE','sMAPE']],mlp],ignore_index=True)
    summary=(all_df.groupby('model').agg(n=('series_id','nunique'),mean_MASE=('MASE','mean'),median_MASE=('MASE','median'),mean_sMAPE=('sMAPE','mean'),median_sMAPE=('sMAPE','median')).reset_index())
    summary.to_csv(out/'phase3_benchmark_summary.csv',index=False)
    pv=all_df.pivot(index='series_id',columns='model',values='MASE')
    tests=[]
    for idx,(model,ref) in enumerate((m,r) for m in ['ETS_AICc','Theta','Fourier_OLS_K2'] for r in ['ResidualMLP: Real-only','ResidualMLP: Real+FGAN (0.25)']):
        row={'comparison':f'{model} - {ref}'}; row.update(paired(pv[model]-pv[ref],20261226+idx,a.bootstrap_reps)); tests.append(row)
    adj=holm([x['wilcoxon_p_raw'] for x in tests])
    for row,p in zip(tests,adj): row['wilcoxon_p_holm_supplementary']=float(p)
    pd.DataFrame(tests).to_csv(out/'phase3_supplementary_paired_tests.csv',index=False)

    # Direct post-hoc alpha contrasts, adjusted as a separate family of six.
    om=outer.groupby(['series_id','arm'],as_index=False).MASE.mean().pivot(index='series_id',columns='arm',values='MASE')
    dose=[]
    for idx,(method,alpha) in enumerate((m,x) for m in ['real_plus_fgan','real_plus_mbb'] for x in ['0.5','1','2']):
        row={'contrast':f'{method} {alpha} - 0.25'}
        row.update(paired(om[f'{method}_alpha_{alpha}']-om[f'{method}_alpha_0.25'],20261226+idx,a.bootstrap_reps))
        row['win_rate_high_alpha_lower_MASE']=row.pop('win_rate_first_lower_MASE'); dose.append(row)
    adj=holm([x['wilcoxon_p_raw'] for x in dose])
    for row,p in zip(dose,adj): row['wilcoxon_p_holm_supplementary']=float(p)
    pd.DataFrame(dose).to_csv(out/'phase3_direct_dose_contrasts.csv',index=False)

    cohort=json.loads(Path(a.cohort).read_text(encoding='utf-8'))
    lengths=pd.DataFrame([{'series_id':str(s['series_id']),'development_length':len(s['development']),'internal_training_length':len(s['development'])-18} for s in cohort['series']])
    lengths['length_stratum']=np.where(lengths.development_length<=51,'48-51 months','52-61 months')
    lengths.to_csv(out/'phase3_series_length_metadata.csv',index=False)
    val=pd.read_csv(a.validation); val['series_id']=val.series_id.astype(str); val=val.merge(lengths,on='series_id',validate='many_to_one')
    real=val[val.arm=='real_only'].groupby('series_id').MASE.mean()
    fg=val[val.arm=='real_plus_fgan'].groupby(['series_id','alpha']).MASE.mean().unstack()
    ir=[]
    for group in ['All','48-51 months','52-61 months']:
        ids=set(lengths.series_id) if group=='All' else set(lengths.loc[lengths.length_stratum==group,'series_id'])
        rr=real[real.index.isin(ids)]; ff=fg[fg.index.isin(ids)]
        for alpha in sorted(ff.columns):
            d=ff[alpha]-rr
            ir.append({'stage':'internal_validation','length_stratum':group,'alpha':float(alpha),'n_series':len(d),'mean_MASE':float(ff[alpha].mean()),'mean_delta_vs_real':float(d.mean()),'median_delta_vs_real':float(d.median()),'win_rate':float((d<0).mean()),'SE_delta':float(d.std(ddof=1)/np.sqrt(len(d)))})
    pd.DataFrame(ir).to_csv(out/'phase3_internal_alpha_by_length.csv',index=False)
    oo=[]
    for group,sub in lengths.groupby('length_stratum'):
        ids=list(sub.series_id); ref=om.loc[ids,'real_only']
        for method in ['real_plus_fgan','real_plus_mbb']:
            for alpha in ['0.25','0.5','1','2']:
                vals=om.loc[ids,f'{method}_alpha_{alpha}']; d=vals-ref
                oo.append({'stage':'outer_test','length_stratum':group,'method':method,'alpha':float(alpha),'n_series':len(d),'mean_arm_MASE':float(vals.mean()),'mean_delta_vs_real':float(d.mean()),'median_delta_vs_real':float(d.median()),'win_rate':float((d<0).mean())})
    pd.DataFrame(oo).to_csv(out/'phase3_outer_alpha_by_length.csv',index=False)
    print(f'Reproduced Phase 3 analysis tables: {out.resolve()}')

if __name__=='__main__': main()
