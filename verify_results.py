"""Check derived results and an optional independent rerun."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT=Path(__file__).resolve().parent

def verify(candidate=None):
    saved=ROOT/'results'
    path=Path(candidate) if candidate else saved
    metadata=json.loads((path/'metadata.json').read_text())
    assert metadata['full_run'], 'A quick run is not the full study.'
    folds=pd.read_csv(path/'fold_results.csv')
    preds=pd.read_csv(path/'predictions.csv')
    summary=pd.read_csv(path/'summary.csv').set_index('model')
    assert len(folds)==80 and len(preds)==2848
    for (repeat,fold,model),g in preds.groupby(['repeat','fold','model']):
        row=folds[(folds['repeat']==repeat)&(folds.fold==fold)&(folds.model==model)].iloc[0]
        np.testing.assert_allclose(row.accuracy,accuracy_score(g.true,g.predicted),atol=1e-12)
        np.testing.assert_allclose(row.macro_f1,f1_score(g.true,g.predicted,average='macro'),atol=1e-12)
    for (repeat,model),g in preds.groupby(['repeat','model']):
        assert sorted(g.row.tolist())==list(range(178))
    for model,g in folds.groupby('model'):
        np.testing.assert_allclose(summary.loc[model,'mean_accuracy'],g.accuracy.mean(),atol=1e-12)
        np.testing.assert_allclose(summary.loc[model,'mean_macro_f1'],g.macro_f1.mean(),atol=1e-12)
        np.testing.assert_allclose(summary.loc[model,'sd_accuracy'],g.accuracy.std(),atol=1e-12)
    partitions=json.loads((path/'partitions.json').read_text())
    assert len(partitions)==10
    for p in partitions:
        assert not set(p['train'])&set(p['test'])
        assert sorted(p['train']+p['test'])==list(range(178))
    assert metadata['sanity_checks']['passed']
    if candidate:
        cols=['repeat','fold','model','accuracy','macro_f1','setting','C']
        pd.testing.assert_frame_equal(folds[cols],pd.read_csv(saved/'fold_results.csv')[cols],check_exact=False,atol=1e-10,rtol=1e-10)
        pd.testing.assert_frame_equal(preds,pd.read_csv(saved/'predictions.csv'))
    print('PASS: predictions, scores, fold coverage, train/test separation and circuit checks.' + (' Rerun matches original scores and predictions.' if candidate else ''))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate');a=p.parse_args();verify(a.candidate)
