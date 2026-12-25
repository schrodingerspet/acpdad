"""Plot archived evaluation results. No fitting or threshold selection."""
from pathlib import Path
import ast, csv
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
import matplotlib.font_manager as fm
font='Liberation Serif'
fm.findfont(font,fallback_to_default=False)
ink='#162e44'; teal='#006d70'; rust='#983f22'; pale='#e0efee'
mpl.rcParams.update({'font.family':font,'font.size':8.5,'pdf.fonttype':42,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.size':2,'ytick.major.size':2})
out=Path('paper');out.mkdir(exist_ok=True)
def save(name):
 plt.savefig(out/(name+'.pdf'),metadata={'CreationDate':None});plt.close()
def canvas(height):
 fig=plt.figure(figsize=(3.48,height/72))
 ax=fig.add_axes([0,0,1,1],xlim=(0,250),ylim=(0,height));ax.axis('off')
 return ax
def label(x,y,t,b=False,c=ink,align='center',fs=8.5):
 ax.text(x,y,t,ha=align,va='center',weight='bold' if b else 'normal',color=c,fontsize=fs)
def box(x,y,w,a,b,c=ink,dashed=False):
 ax.add_patch(Rectangle((x,y),w,26,facecolor=pale if c==teal else '#fff6ee' if dashed else '#f1f4f7',edgecolor=c,lw=.8,ls='--' if dashed else '-'))
 label(x+w/2,y+18,a,True,c);label(x+w/2,y+8,b,fs=8.1)
def arrow(x,y,z,t):
 ax.annotate('',xy=(z,t),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',lw=.85,color=ink,shrinkA=0,shrinkB=.8))
# Only read the archived evaluator code as text. Never run its training functions.
import ast,re
def src(name):return Path('source',name+'.py').read_text()
groups={v.targets[0].id:ast.literal_eval(v.value) for v in ast.parse(src('learn')).body if isinstance(v,ast.Assign) and v.targets[0].id in ('TIMING','PHYS')}
prefix=int(re.search(r'pre=t<(\d+)',src('data'))[1])/1000
assert 'pre=t<2000' in src('follow_data') and 'D=np.median' in src('data')
assert 'features(r[j]' in src('experiment') and 'ALL=TIMING+PHYS' in src('learn')
assert 'self.multiplier*H' in src('monitor') and 't<self.until' in src('monitor')
ax=canvas(206)
box(1,179,248,'Offline evaluation only','SITL recordings and offline disturbances on copies only',rust,True)
arrow(125,179,125,170)
box(1,143,248,'Receiver telemetry input','Position arrivals, attitude timestamps and display altitude')
arrow(125,143,125,134)
box(1,107,248,f'Original {prefix:g} s prefix','Position arrival times, source times and paired attitude times')
arrow(76,107,76,98);arrow(202,107,202,98)
box(1,71,151,'Classifier calibration','Host period H, source period B, offset D',teal)
box(156,71,93,'Silence timer','Arrival gaps and hold')
arrow(76,71,76,62)
box(1,35,151,'Features per delivered position',f"{len(groups['TIMING'])} timing + {len(groups['PHYS'])} physical",teal)
arrow(76,35,76,28)
box(1,1,151,'LR, boosting or rule','Benign, replay or FDI',teal)
arrow(202,71,202,62)
box(156,35,93,'Silence warning','Separate, unscored')
save('architecture')
data=pd.read_csv('decisions.csv.gz',dtype={'case':str}).query('rate==8')
follow=pd.read_csv('follow.csv.gz',dtype={'case':str}).query('rate==8')
d=data.query("suite=='main'")
assert d.groupby(['flight','case']).size().eq(192).all() and d.shape[0]==29952 and d.flight.nunique()==12
assert d.L5.equals(d.latch)
ref=pd.read_csv('per_flight.csv').query('rate==8')
classes=['Benign','Replay','FDI']
def matrix(g,k):
 return pd.crosstab(g.reference,g[k]).reindex(index=range(3),columns=range(3),fill_value=0).values
summary={};rows=[]
for k in ['L5','latch','H5','T5','P5','M5']:
 vals=[]
 for f,g in d.groupby('flight'):
  m=matrix(g,k);r=ref[(ref.flight==f)&(ref.model==k)].iloc[0]
  assert np.array_equal(m,ast.literal_eval(r.matrix))
  vals.append(100*np.mean(m.diagonal()/m.sum(1)))
  assert np.isclose(vals[-1],r.macro)
 m=matrix(d,k);tp=m.diagonal()
 scores=100*np.column_stack([tp/m.sum(0),tp/m.sum(1),2*tp/(m.sum(0)+m.sum(1))])
 summary[k]=(m,scores,np.mean(vals))
 for i,c in enumerate(classes):rows.append([k,c,*m[i],*scores[i],np.mean(vals)])
pd.DataFrame(rows,columns=['model','truth',*classes,'precision_pct','recall_pct','F1_pct','mean_flight_macro_pct']).to_csv('metrics.csv',index=False)
ax=canvas(90)
for x,k,title in [(0,'L5','LR and memory rule'),(127,'H5','Boosting')]:
 label(x+61,83,title,True,teal)
 for j,t in enumerate(classes):label(x+47+30*j,68,t,True,fs=8)
 m=summary[k][0]
 for i,c in enumerate(classes):
  u=51-i*20
  label(x+1,u,c,align='left',fs=8.2)
  for j,v in enumerate(m[i]):
   level=(v/m[i].sum())**.72
   color=np.array(to_rgb(ink))*level+(1-level)*np.array(to_rgb('#f2f5f7'))
   ax.add_patch(Rectangle((x+32.5+30*j,u-9.5),29,19,fc=color))
   label(x+47+30*j,u,f'{v:,}',i==j,'white' if level>.56 else ink,fs=8.3)
save('errors')
def grouped(name,labels,series,Y,limit,marks,unit):
 fig,ax=plt.subplots(figsize=(3.48,1.86 if name=='ablation' else 1.65))
 fig.subplots_adjust(left=.17,right=.982,top=.805,bottom=.22)
 x=np.arange(len(labels));w=.81/len(series)
 for j,(key,fc,hatch) in enumerate(zip(series,[ink,'#a2ceca','#ffffff'],['','///','..'])):
  bars=ax.bar(x+(j-(len(series)-1)/2)*w,Y[:,j],w*.93,color=fc,hatch=hatch,edgecolor=ink,linewidth=.55,label=key)
  if name=='trade':ax.bar_label(bars,labels=[f'{v:,}' for v in Y[:,j]],padding=1,fontsize=8)
 ax.set_xticks(x,labels,fontsize=8)
 ax.set_yticks(marks);ax.set_ylim(0,limit);ax.set_ylabel(unit,labelpad=1)
 ax.grid(axis='y',lw=.4,color='#bdc9d0');ax.set_axisbelow(True)
 ax.legend(ncol=len(series),loc='lower center',bbox_to_anchor=(.46,1),frameon=False,handlelength=1.45,handletextpad=.4,columnspacing=1,fontsize=8)
 save(name)
models=['H5','T5','P5','M5']
recall=np.array([summary[k][1][:,1] for k in models])
# Identical class supports imply pooled recall equals mean flight recall.
assert d.groupby(['flight','reference']).size().unstack().nunique().eq(1).all()
grouped('ablation',['Full','Timing\nonly','Physical\nonly','No memory\nbit'],classes,recall,102,[0,25,50,75,100],'Recall (%)')
keys=['H5','HX','HD']
counts=[]
for case,truth in [('unordered100',0),('gradual',1)]:
 g=follow[(follow.suite=='main')&(follow.case==case)]
 assert g.reference.eq(truth).all() and len(g)==2304 and g.flight.nunique()==12
 counts.append(g[keys].eq(1).sum())
trade=pd.DataFrame(counts,index=['false_replay','staircase_detected'])
trade.to_csv('follow_counts.csv')
grouped('trade',['Noise-trained','Expanded','Extended'],['False replay labels','Staircase detections'],trade.values.T,2800,[0,768,1536,2304],'Positions')
records=[]
for split,df in [('primary',data),('follow',follow)]:
 late=df[(df.suite=='reset')&(df.case=='missed')]
 assert len(late)==1920 and late.reference.eq(1).all()
 for k in df.columns[df.columns.get_loc('suite')+1:]:
  if k in ('same','repeat_state'):continue
  records.append([split,k,len(late),int(late[k].eq(1).sum())])
pd.DataFrame(records,columns=['sample','method','positions','detected']).to_csv('late_start.csv',index=False)
points=[]
for name,df,models in [('noise',data,[('H0','Base HGB'),('H5','Noise HGB')]),('offset',follow,[('H5','Noise HGB'),('HX','Expanded'),('HD','Extended')])]:
 fig,ax=plt.subplots(figsize=(3.48,1.78));fig.subplots_adjust(left=.155,right=.96,top=.81,bottom=.25)
 for (k,t),color,mark,ls in zip(models,[rust,ink,teal],['s','^','o'],['--',':','-']):
  X=[0,1,5,10] if name=='noise' else [0,5,10,20,50];Y=[]
  for x in X:
   if name=='noise' or x==0:
    g=df[(df.suite=='noise') & (df.case.astype(str).isin(['0' if x==0 and name=='noise' else str(x/100 if name=='noise' else .05)]))]
    assert (g.reference==0).all() and len(g)==2304
   else:
    g=df[(df.suite=='offset')&df.case.isin([str(x/100),str(-x/100)])]
    assert (g.reference==2).all() and len(g)==4608
   n=int((g[k]==2).sum());Y.append(100*n/len(g));points.append([name,k,x,n,len(g),Y[-1]])
  ax.plot(X,Y,color=color,marker=mark,ms=(6.6 if k=='HX' else 3.4 if k=='HD' else 4),mfc='white',ls=ls,lw=1.1,label=t)
 ax.set_xticks(X);ax.set_ylim(-5,105);ax.set_yticks([0,25,50,75,100])
 ax.set_ylabel('False FDI labels (%)' if name=='noise' else 'Labelled FDI (%)',labelpad=2)
 ax.set_xlabel('Display noise bound (cm)' if name=='noise' else 'Absolute position offset (cm)',labelpad=1)
 ax.grid(axis='y',lw=.4,color='#bdc9d0');ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,frameon=False,fontsize=8,columnspacing=1,handlelength=1.8,handletextpad=.4)
 save(name)
pd.DataFrame(points,columns=['plot','model','cm','FDI_labels','positions','percent']).to_csv('points.csv',index=False)
