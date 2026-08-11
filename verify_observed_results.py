from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OBS=ROOT/'results'/'observed'
fold=pd.read_csv(OBS/'fold_metrics.csv')
fold=fold[fold.calibration=='raw'].copy()
ref=pd.read_csv(OBS/'main_model_ranking.csv')
metrics=['auc_pr','auc_roc','f1','recall','g_mean','brier','ece']
agg=fold.groupby(['dataset','model'])[metrics].agg(['mean','std'])
agg.columns=[f'{a}_{b}' for a,b in agg.columns]
agg=agg.reset_index()
merged=ref.merge(agg,on=['dataset','model'],suffixes=('_ref','_recalc'))
maxerr=0.0
for metric in metrics:
    for stat in ['mean','std']:
        a=merged[f'{metric}_{stat}_ref'].to_numpy(float)
        b=merged[f'{metric}_{stat}_recalc'].to_numpy(float)
        maxerr=max(maxerr,float(np.nanmax(np.abs(a-b))))
print(f'max absolute aggregate discrepancy: {maxerr:.3e}')
if maxerr>1e-10:
    raise SystemExit('Observed aggregate verification failed')
print('Observed fold metrics reproduce the stored aggregate table exactly.')
