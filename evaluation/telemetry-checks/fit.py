import sys,json,hashlib,joblib,numpy as np
from pathlib import Path
from sklearn.ensemble import IsolationForest
from pymavlink.dialects.v20 import ardupilotmega as mav
from acpdad.sitl.adapter import FeatureAdapter
from acpdad.sitl.advisory import vector,FIELDS
def rows(split):
    root=Path(sys.argv[1])/split
    for plan in json.loads((root/'lock.json').read_text())['plan']:
        p=root/plan['id']
        raw=(p/'flight.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==json.loads((p/'sha256.json').read_text())['flight.json']
        d=json.loads(raw); adapter=FeatureAdapter(plan['id']); parser=mav.MAVLink(None)
        for t,k,h in d['frames']:
            _,row=adapter.consume(parser.decode(bytearray.fromhex(h)),t)
            if row is not None: yield vector(row)
if __name__=='__main__':
    tr=np.array(list(rows('train'))); va=np.array(list(rows('validation')))
    m=IsolationForest(n_estimators=100,random_state=42,n_jobs=1).fit(tr)
    scores=-m.score_samples(va);cut=float(np.quantile(scores,.99,method='higher'))
    print(len(tr),len(va),cut,int((scores>cut).sum()),FIELDS)
    with open(sys.argv[2],'xb') as f:joblib.dump((m,cut,FIELDS),f,compress=3)
