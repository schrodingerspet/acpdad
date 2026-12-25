from pathlib import Path
import json,struct,hashlib
import numpy as np
import pandas as pd
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def recordings(split):
 lock=load(Path(split)/'lock.json')
 if split=='test':
  for f,h in lock['inputs'].items():
   if f!='arducopter' or Path(f).exists():assert sha(f)==h
 assert len(lock['plan'])==(24 if split=='test' else 12)
 for i,p in enumerate(lock['plan']):
  root=Path(split)/p['id']
  for f,h in load(root/'sha256.json').items():assert sha(root/f)==h
  x=load(root/'flight.json');c=load(root/'control.json')
  assert x['disarmed'] and not c[-1]['armed'] and any(z['action']=='redirect' for z in c)
  assert all(x[k]==p[k] for k in ['instance','rate','profile','altitude'])
  pos=[];att=[];hud=[];hidden=set(x['hidden']);last=-1
  for idx,(t,k,h) in enumerate(x['frames']):
   assert last<t<x['stop'];last=t
   if k not in ('GLOBAL_POSITION_INT','VFR_HUD','ATTITUDE'):continue
   b=bytes.fromhex(h)
   assert b[0]==253 and int.from_bytes(b[7:10],'little')=={'GLOBAL_POSITION_INT':33,'ATTITUDE':30,'VFR_HUD':74}[k]
   raw=b[10:10+b[1]].ljust(28,b'\0');r=(t-x['start'])/1e6
   if k=='ATTITUDE':att.append((r,int.from_bytes(raw[:4],'little')))
   elif k=='VFR_HUD':hud.append((r,struct.unpack_from('<f',raw,8)[0]))
   else:
    u,lat,lon,alt,z,vx,vy,vz,_=struct.unpack('<IiiiihhhH',raw)
    pos.append((r,u,alt/1000,z/1000,vz/100,idx in hidden))
  t,u,alt,z,v,hid=np.array(pos).T
  ta,a=np.array(att).T;th,h=np.array(hud).T
  pre=t<2000;assert min(np.diff(u))>0
  H=np.median(np.diff(t[pre]));B=np.median(np.diff(u[pre]))
  j=np.searchsorted(ta,t,side='right')-1
  ok=pre&(j>=0)&(t-ta[j]<=3*H);assert ok.sum()>=5
  D=np.median((a[j]-u)[ok])
  meta=dict(split=split,flight=p['id'],rate=p['rate'])
  yield meta,(t,u,alt,z,v,hid,ta,a,th,h,H,B,D),np.random.default_rng(42+i+{'train':0,'validation':100,'test':200}[split])
def queue(t,d):
 return np.maximum.accumulate(t+((t>=4000)&(t<10000))*d)
