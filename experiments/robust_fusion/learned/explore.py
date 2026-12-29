# Exploratory (not in PROTOCOL): health check in front of the learned model; thresholds from validation only
import pickle,sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import report as R
D=sys.argv[1].rstrip('/')+'/'
def load(a):
    sp,k=a; out=[]
    for f in pickle.load(open(f'{D}{sp}_{k}.pkl','rb')):
        c=R.claims(f); r,h,hi=R.judge(f)
        di,dr=R.dead(f['raw'][0]),R.dead(f['raw'][1])
        for s in (0,1,2):
            n=f'full_s{s}'
            r[f'gated_s{s}']=r['rgb'] if di and not dr else (r['ir'] if dr and not di else ((0.,False,False) if di and dr else r[n]))
        out.append((f['seq'],r,h,hi))
    return a,out
F=['clean']+R.FAULTS
with ProcessPoolExecutor(4) as e: J=dict(e.map(load,[(s,k) for s in('val','test') for k in F]))
kinds={m:([m] if m in('max_score','health_gate','mid_aux') else [f'{m}_s{s}' for s in(0,1,2)]) for m in('mid_aux','max_score','health_gate','augment','full','gated')}
thr={}
for n in sum(kinds.values(),[]):
    x=[(r[1][n][0],r[1][n][2]) for k in ['clean']+R.TEST_SEEN for r in J['val',k]]
    s=np.array([v[0] for v in x]);ok=np.array([v[1] for v in x]);o=np.argsort(-s,kind='stable');thr[n]=s[o][np.argmax(np.cumsum(np.where(ok[o],1,-1)))]
def per(kd,k,m,sel):
    recs={}
    for r in J['test',k]:
        if sel(r[0]) : recs.setdefault(r[0][:15],[]).append(r)
    v=[]
    for q in sorted(recs):
        w=[]
        for n in kinds[kd]:
            if m=='wrong': w.append(np.mean([r[1][n][0]>=thr[n] and not r[1][n][2] for r in recs[q]]))
            else:
                h,i=(3,1) if m=='ir_frame' else (2,2)
                z=[r[1][n][0]>=thr[n] and r[1][n][i] for r in recs[q] if r[h]]; w.append(np.mean(z) if z else np.nan)
        v.append(np.mean(w))
    return np.array(v)
sel=lambda s:s not in R.DEV
T={(kd,m,k):per(kd,k,m,sel) for kd in kinds for m in('ir_frame','located','wrong') for k in F}
rng=np.random.default_rng(0)
def diff(a,b,m,fs):
    d=np.mean([T[a,m,k]-T[b,m,k] for k in fs],0);d=d[np.isfinite(d)];bs=[rng.choice(d,len(d)).mean() for _ in range(5000)]
    return '%+.3f [%+.3f,%+.3f]'%(d.mean(),*np.percentile(bs,[2.5,97.5]))
for kd in kinds: print(kd,{m:round(float(np.mean([np.nanmean(T[kd,m,k]) for k in R.FAULTS])),3) for m in('ir_frame','located','wrong')},'clean',[round(float(np.nanmean(T[kd,m,'clean'])),3) for m in('ir_frame','located','wrong')])
nf=[k for k in R.FAULTS if 'freeze' not in k]; noir=[k for k in R.FAULTS if k!='ir_freeze']
for a,b in(('full','max_score'),('full','health_gate'),('full','augment'),('gated','max_score'),('gated','health_gate'),('gated','full')):
    for m in('ir_frame','located','wrong'): print(a,'-',b,m,'hepsi',diff(a,b,m,R.FAULTS),'| ir_freeze haric',diff(a,b,m,noir),'| donmasiz',diff(a,b,m,nf),'| gorulmemis',diff(a,b,m,R.TEST_UNSEEN))
for k in('ir_black','ir_freeze','rgb_freeze'): print(k,{kd:[round(float(np.nanmean(T[kd,m,k])),3) for m in('ir_frame','located','wrong')] for kd in('full','health_gate','gated')})
