import glob,os,numpy as np,cv2,torch,timm,time,json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
torch.set_num_threads(4);O=__import__('os').environ.get('AVID_DIR','/tmp/avid')+'/d/'
net=timm.create_model('resnet18',pretrained=False,num_classes=0,checkpoint_path='').eval();from safetensors.torch import load_file;print(net.load_state_dict({k:v for k,v in load_file(__import__('os').environ.get('AVID_DIR','/tmp/avid')+'/r18.safetensors').items() if not k.startswith('fc.')}))
V=sorted('/'.join(x.rstrip('/').split('/')[-2:]) for x in glob.glob(O+'images/ir/*/*/'))
import json as _j;F_=_j.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'folds.json')))
f=lambda i:F_[V[i]]['fold']
X={k:[] for k in('bg_rgb','bg_ir','crop_rgb','crop_ir')};y=[];g=[];sp=[];sq=[]
for i,v in enumerate(V):
    for q in sorted(glob.glob(f'{O}labels/{v}/*.txt'))[::3]:
        n=os.path.basename(q)[:-4];L=[list(map(float,z.split()[:5])) for z in open(q) if z.strip()]
        im={m:cv2.imread(f'{O}images/{m}/{v}/{n}.jpg') for m in('rgb','ir')}
        if not L or any(a is None for a in im.values()):continue
        bx=[(int(c[1]*320),int(c[2]*256),c[3]*320,c[4]*256) for c in L]
        for m,a in im.items():
            mk=np.zeros(a.shape[:2],np.uint8)
            for x_,y_,w,h in bx: r=int(max(w,h)/2+6);cv2.rectangle(mk,(x_-r,y_-r),(x_+r,y_+r),255,-1)
            X['bg_'+m].append(cv2.resize(cv2.inpaint(a,mk,3,cv2.INPAINT_TELEA),(160,128)))
            x_,y_,w,h=bx[0];P=cv2.copyMakeBorder(a,20,20,20,20,cv2.BORDER_REFLECT);X['crop_'+m].append(cv2.resize(P[y_:y_+40,x_:x_+40],(96,96),interpolation=cv2.INTER_CUBIC))
        y.append(int(L[0][0]));g.append(f(i));sp.append(v[:3]=='val');sq.append(i)
y,g,sp,sq=map(np.array,(y,g,sp,sq))
def emb(I):
    a=torch.from_numpy(np.stack(I)[...,::-1].copy()).permute(0,3,1,2).float()/255;a=(a-torch.tensor([.485,.456,.406]).view(3,1,1))/torch.tensor([.229,.224,.225]).view(3,1,1)
    with torch.inference_mode():return torch.cat([net(b) for b in a.split(64)]).numpy()
t=time.time();E={k:emb(v) for k,v in X.items()};print(len(y),'frames',round(time.time()-t),'s')
E['bg_fuse']=np.hstack([E['bg_rgb'],E['bg_ir']]);E['crop_fuse']=np.hstack([E['crop_rgb'],E['crop_ir']])
E['mean_colour']=np.stack([np.r_[a.mean((0,1)),b.mean((0,1))] for a,b in zip(X['bg_rgb'],X['bg_ir'])])
mk=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=2000,class_weight='balanced'))
w=1/np.bincount(sq)[sq]
for k,e in E.items():
    m=mk().fit(e[~sp],y[~sp]);a=m.predict_proba(e[sp])[:,1]
    o=np.zeros(len(y))
    for tr,te in GroupKFold(4).split(e,y,g):o[te]=mk().fit(e[tr],y[tr]).predict_proba(e[te])[:,1]
    sh=np.isin(g,[z for z in set(g) if len(set(y[g==z]))>1])
    print(f"{k:12s} official val: AUC {roc_auc_score(y[sp],a,sample_weight=w[sp]):.3f} balacc {balanced_accuracy_score(y[sp],a>.5,sample_weight=w[sp]):.3f} | scene-disjoint CV: AUC {roc_auc_score(y,o,sample_weight=w):.3f} balacc {balanced_accuracy_score(y,o>.5,sample_weight=w):.3f}")
