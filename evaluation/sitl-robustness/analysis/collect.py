from pathlib import Path
import sys,concurrent.futures,json,hashlib,subprocess
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def snapshot():
 return {str(p):digest(p) for p in [Path('arducopter'),Path('copter.parm'),Path('fly.py'),Path('collect.py'),Path('protocol.txt'),*sorted(Path('src').rglob('*.py'))]}
base=snapshot()
assert base['arducopter']=='caed35e4cb796ec06cac40b09566a18251771486b1cbac5e2bf16b7a5ed5045d'
plan=[]
validation=sys.argv[1]=='validation'
for j in range(12 if validation else 24):
 r=8 if validation else [8,4,8,2][j%4]
 heading=j*30+2 if validation else (j//4)*60+[17,27,47,57][j%4]
 plan.append(dict(id=f'run{j:02d}',split=sys.argv[1],altitude=round((4.03+j*.32) if validation else (4.19+j*.16),2),profile=str(heading),turn=True,instance=(26 if validation else 85)+j,rate=r))
dest=Path(sys.argv[1]);dest.mkdir()
(dest/'lock.json').write_text(json.dumps(dict(inputs=base,plan=plan),indent=2))
def worker(p):
 assert base==snapshot()
 d=dest/p['id']
 result=subprocess.run([sys.executable,'fly.py',str(p['instance']),str(p['altitude']),str(d),p['profile'],str(p['rate']),str(int(p['turn']))])
 assert base==snapshot()
 if result.returncode:print('failed',p,flush=True);return
 (d/'sha256.json').write_text(json.dumps({f:digest(d/f) for f in ['flight.json','control.json','process.log']}))
with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(worker,plan))
