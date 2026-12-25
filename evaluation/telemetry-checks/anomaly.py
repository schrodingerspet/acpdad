"""Post hoc benign-only anomaly diagnostic. No original models modified."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from experiment import replica, scenarios, recordings, ALL
def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    train=pd.concat([replica('train',e) for e in (0,.05)],ignore_index=True).query('reference==0')
    val=pd.concat([replica('validation',e) for e in (0,.05)],ignore_index=True).query('reference==0')
    scaler=StandardScaler().fit(train[ALL])
    model=IsolationForest(n_estimators=100,random_state=42,n_jobs=1).fit(scaler.transform(train[ALL]))
    score=lambda df:-model.score_samples(scaler.transform(df[ALL]))
    threshold=float(np.quantile(score(val),.99,method='higher'))
    original=pd.read_csv(Path(sys.argv[2]))
    rows=[]
    for i,(meta,d,_) in enumerate(recordings('test')):
        frame=scenarios(meta,d,i)
        frame=frame[frame.suite.isin(['main','reset'])].copy()
        orig=original[(original.flight==meta['flight']) & original.suite.isin(['main','reset'])]
        assert len(frame)==len(orig)
        for col in ('case','reference','index','suite'):
            assert np.array_equal(frame[col].to_numpy(),orig[col].to_numpy()),col
        o=frame[['flight','case','suite','rate','reference','index']].copy()
        o['HGB']=orig.H5.to_numpy();o['anomaly_score']=score(frame);o['anomaly']=o.anomaly_score>threshold
        o['union_warning']=(o.HGB!=0)|o.anomaly
        rows.append(o)
    p=pd.concat(rows,ignore_index=True);p.to_csv(dest/'predictions.csv.gz',index=False)
    rows=[]
    for (suite,ref),g in p.groupby(['suite','reference']):
        rows.append(dict(suite=suite,reference=int(ref),n=len(g),hgb=int((g.HGB!=0).sum()),anomaly=int(g.anomaly.sum()),union=int(g.union_warning.sum())))
    s=dict(training_benign=len(train),validation_benign=len(val),threshold=threshold,validation_flags=int((score(val)>threshold).sum()),counts=rows)
    (dest/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':main(Path(sys.argv[1]))
