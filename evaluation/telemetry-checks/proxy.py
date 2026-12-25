import os,sys,time,subprocess,json,tempfile
from pathlib import Path
os.environ['MAVLINK20']='1'
from pymavlink import mavutil
from acpdad.sitl.adapter import FeatureAdapter
from acpdad.sitl.detector import TransferDetector
root=Path(os.environ['SITL_ASSETS']).resolve()
proxy=Path(sys.argv[1]).resolve()
det=TransferDetector(os.environ['SITL_MODEL'])
a=FeatureAdapter('proxy')
ports=[14550,14552,14600]
streams=[mavutil.mavlink_connection(f'udpin:127.0.0.1:{p}') for p in ports]
with tempfile.TemporaryDirectory() as tmp,open('proxy-process.log','wb') as f:
 procs=[]
 try:
  def launch(cmd):procs.append(subprocess.Popen(cmd,cwd=tmp,stdout=f,stderr=f))
  launch([str(root/'arducopter'),'-w','-I','45','--model','quad','--speedup','2','--defaults',str(root/'copter.parm')])
  time.sleep(1)
  launch([sys.executable,str(proxy),'--master=tcp:127.0.0.1:6210','--daemon','--streamrate=8','--mav20']+[f'--out=udp:127.0.0.1:{p}' for p in ports])
  until=time.monotonic()+15
  counts=[{} for _ in ports];events=[]
  while time.monotonic()<until:
   for i,c in enumerate(streams):
    m=c.recv_match(blocking=False)
    if m is None:continue
    k=m.get_type();counts[i][k]=counts[i].get(k,0)+1
    if i==0 and k=="HEARTBEAT" and counts[i][k] in (1,5,10): c.mav.request_data_stream_send(1,1,0,8,1)
    if i==1:
     _,row=a.consume(m,time.monotonic_ns())
     if row is not None:events.append(det.predict(a,row)['review_warning'])
   time.sleep(.0005)
  print(json.dumps(dict(ports=ports,counts=counts,decisions=len(events),flags=sum(events))))
  assert all(c.get('HEARTBEAT') and c.get('GLOBAL_POSITION_INT') for c in counts) and events
 finally:
  for p in reversed(procs):
   p.terminate()
   try:p.wait(3)
   except subprocess.TimeoutExpired:p.kill();p.wait()
