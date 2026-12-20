"""Final drone detector: the same small CNN, trained on ALL labelled candidates (MMAUD V1: 5 sequences, V2/V3: 5 sessions).
Its expected accuracy is the leave-one-out validation reported in the model card (this model has no held-out test of its own)."""
import numpy as np, torch, time, json
from cnn import train
V1=[f"/home/claude/mmaud_fusion/cand_{s}.npz" for s in ["Avata","M300","Mavic2","Mavic3","Pham4"]]
V2=[f"/home/claude/v2fusion/cand_{s}.npz" for s in ["m300s1","m300s2","m30s1","m30s2","p4s2"]]
rng=np.random.default_rng(0); X,Y=[],[]; info={}
for p in V1+V2:
    c=np.load(p); y=c["y"]; k=(y==1)|(rng.random(len(y))<0.08); X.append(c["crops"][k]); Y.append(y[k]); info[p.split("cand_")[1][:-4]]=dict(pos=int(y.sum()),neg_used=int((k&(y==0)).sum()))
X=np.concatenate(X); Y=np.concatenate(Y); t=time.time()
m=train(X,Y,epochs=6); torch.save(m.state_dict(),"drone_cnn.pt")
json.dump(dict(n_crops=int(len(Y)),n_pos=int(Y.sum()),per_sequence=info,input="32x32 crop: BGR + frame-difference channel, uint8/255",train_s=round(time.time()-t)),open("train_info.json","w"),indent=1)
print("saved", len(Y), "crops", int(Y.sum()), "positives", round(time.time()-t), "s", flush=True)
