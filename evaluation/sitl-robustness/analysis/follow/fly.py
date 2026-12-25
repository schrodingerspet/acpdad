import os,time,sys,json,subprocess,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
os.environ['MAVLINK20']='1'
from pymavlink import mavutil
from acpdad.sitl.controller import SitlController
def fly(i,alt,dest):
 d=Path(dest).resolve();d.mkdir(parents=True)
 cmd=[str(root/'arducopter'),'-w','-I',str(i),'--model','quad','--speedup','4','--defaults',str(root/'copter.parm')]
 log=[];rows=[]
 with open(d/'process.log','wb') as f:
  proc=subprocess.Popen(cmd,cwd=d,stdout=f,stderr=f)
  try:
   time.sleep(.85)
   if proc.poll()!=None:raise RuntimeError('SITL startup')
   addr=f'tcp:127.0.0.1:{5760+i*10}'
   c=mavutil.mavlink_connection(addr,source_system=255,retries=4)
   ctrl=SitlController(c,mavutil,addr,log)
   ctrl.wait_heartbeat(10)
   c.mav.request_data_stream_send(ctrl.target_system,ctrl.target_component,0,int(sys.argv[5]),1)
   ctrl.arm_guided(25)
   attained=ctrl._takeoff_and_wait(alt,15)
   profile=sys.argv[4]
   origin=c.recv_match(type='GLOBAL_POSITION_INT',blocking=True,timeout=2)
   assert origin
   if profile!='hover':
    import math
    angle=math.radians(float(profile))
    north,east=600*math.cos(angle),600*math.sin(angle)
    ctrl._send_position_target(origin.lat+round(north*1e7/111320),origin.lon+round(east*1e7/(111320*0.815)),alt)
   start=time.monotonic_ns()
   hidden=[];waiting=False
   def record(conn,message):
    if message.get_type()!='BAD_DATA':
     if waiting:hidden.append(len(rows))
     rows.append([time.monotonic_ns(),message.get_type(),bytes(message.get_msgbuf()).hex()])
   c.message_hooks.append(record)
   turned=False
   while time.monotonic_ns()-start<20_000_000_000:
    m=c.recv_match(blocking=True,timeout=.05)
    t=time.monotonic_ns()
    if int(sys.argv[6]) and not turned and t-start>=7_000_000_000:
     waiting=True
     ctrl._send_position_target(origin.lat-round(east*1e7/111320),origin.lon+round(north*1e7/(111320*0.815)),alt)
     waiting=False
     turned=True;log.append(dict(action="redirect",time_ns=t))
   c.message_hooks.remove(record)
   stop=time.monotonic_ns()
   ctrl.set_mode('LAND',timeout_s=10)
   ctrl._wait_armed(False,20)
   c.close()
   (d/'flight.json').write_text(json.dumps(dict(rate=int(sys.argv[5]),profile=profile,instance=i,altitude=alt,attained=attained,start=start,stop=stop,frames=rows,hidden=hidden,disarmed=True)))
   print(d.name,alt,len(rows),sum(r[1]=='GLOBAL_POSITION_INT' for r in rows),flush=True)
  finally:
   (d/'control.json').write_text(json.dumps(log,default=str))
   proc.terminate()
   try:proc.wait(timeout=3)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':fly(int(sys.argv[1]),float(sys.argv[2]),sys.argv[3])
