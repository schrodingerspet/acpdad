"""Offline evaluation of the original SITL checkpoint and watchdog, not a new live attack."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from pymavlink.dialects.v20 import ardupilotmega as mav
from acpdad.sitl.adapter import FeatureAdapter
from acpdad.sitl.detector import TransferDetector
from acpdad.sitl.watchdog import CausalTelemetryWatchdog
from acpdad.simulation import BASE
def main(repo, recordings, out):
    out.mkdir(parents=True,exist_ok=True)
    detector=TransferDetector(repo/'models/sitl')
    cfg=json.loads((repo/'config/sitl.json').read_text())
    max_gap=float(cfg['collection']['max_gap_s'])
    parser=mav.MAVLink(None)
    allrows=[]; timers=[]; errors={}
    lock=json.loads((recordings/'lock.json').read_text())
    for plan in lock['plan']:
        if plan['rate']!=8:continue
        root=recordings/plan['id']
        for f,h in json.loads((root/'sha256.json').read_text()).items():
            assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
        x=json.loads((root/'flight.json').read_text())
        assert x['disarmed']
        frames=[]; positions=[]
        for t,k,h in x['frames']:
            ts=t-x['start']
            if ts>=10_000_000_000:break
            try:m=parser.decode(bytearray.fromhex(h))
            except Exception as exc:
                errors[k]=errors.get(k,0)+1
                raise ValueError((k,str(exc))) from exc
            if k=='GLOBAL_POSITION_INT':positions.append(m)
            frames.append((ts,k,m))
        for case in ['clean','lag4','lag16','offset+0.5','offset-0.5','offset+2','offset-2']:
            adapter=FeatureAdapter(plan['id'],max_gap_s=max_gap);j=0
            for t,k,m in frames:
                active=4e9<=t<10e9
                if k=='GLOBAL_POSITION_INT':
                    j+=1
                    if active and case.startswith('lag'):m=positions[j-1-int(case[3:])]
                    if active and case.startswith('offset'):
                        dz=int(round(float(case[6:])*1000))
                        enc=mav.MAVLink(None,srcSystem=m.get_srcSystem(),srcComponent=m.get_srcComponent());enc.seq=m.get_seq()
                        modified=mav.MAVLink_global_position_int_message(m.time_boot_ms,m.lat,m.lon,m.alt+dz,m.relative_alt+dz,m.vx,m.vy,m.vz,m.hdg)
                        m=parser.decode(bytearray(modified.pack(enc)))
                _,row=adapter.consume(m,int(t))
                if row is None or not active:continue
                from acpdad.sitl.advisory import vector
                pred={'prediction':'pending','stage':'pending'}
                label='Benign' if case=='clean' else 'Replay' if case.startswith('lag') else 'FDI'
                allrows.append(dict(flight=plan['id'],case=case,reference=label,t_ns=t,prediction=pred['prediction'],stage=pred['stage'],features=vector(row),residual=row['vertical_residual_m'],**{n:row[n] for n in ['source_regression','sequence_gap','duplicate_payload']}))
        for case in ['clean','omission']:
            w=CausalTelemetryWatchdog()
            tpos={t for t,k,m in frames if k=='GLOBAL_POSITION_INT' and not (case=='omission' and 4e9<=t<5e9)}
            # Deterministic 10 ms receiver-clock tick grid; include exact arrivals.
            event_times=sorted(tpos|set(range(0,10_000_000_000,10_000_000)))
            first=None;false_ticks=0;target_ticks=0;detected_ticks=0
            for t in event_times:
                if t in tpos:w.update(t)
                if t%10_000_000:continue
                alarm=w.check_at_time(t) or w.is_silent
                active=case=='omission' and 4e9<=t<5e9
                if active:
                    target_ticks+=1;detected_ticks+=alarm
                    if alarm and first is None:first=t
                else:false_ticks+=alarm
            timers.append(dict(flight=plan['id'],case=case,active_ticks=target_ticks,detected_ticks=detected_ticks,other_ticks_flagged=false_ticks,first_delay_ms=(first-4e9)/1e6 if first is not None else None))
        print(plan['id'],flush=True)
    p=pd.DataFrame(allrows)
    base=pd.read_csv(sys.argv[4])
    keys=['flight','case','reference','t_ns']
    assert p[keys].equals(base[keys])
    assert np.allclose(p.residual,base.residual,equal_nan=True)
    a=detector.advisory
    base['score']=-a.model.score_samples(np.stack(p.features))
    base['flag']=base.score>a.limit
    base['supervised']=base.prediction!='Benign'
    base['union']=base.flag | base.supervised
    base['additional']=base.flag & ~base.supervised
    base.to_csv(out/'combined.csv.gz',index=False)
    print(base.groupby('case').agg(n=('score','size'),initial=('supervised','sum'),IF=('flag','sum'),combined=('union','sum'),extra=('additional','sum')).to_csv())
    pd.DataFrame(timers).to_csv(out/'timer.csv',index=False)
if __name__=='__main__':main(*map(Path,sys.argv[1:4]))
