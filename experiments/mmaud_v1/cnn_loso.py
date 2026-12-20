"""CNN detector, leave-one-sequence-out: each sequence's candidates are scored by a CNN that never saw that sequence."""
import numpy as np, time
from cnn import train, predict
from common import SEQS
D={s:np.load(f"cand_{s}.npz") for s in SEQS}
for test in SEQS:
    t=time.time(); rng=np.random.default_rng(0); C,Y=[],[]
    for s in SEQS:
        if s==test: continue
        y=D[s]["y"]; k=(y==1)|(rng.random(len(y))<0.08); C.append(D[s]["crops"][k]); Y.append(y[k])
    m=train(np.concatenate(C),np.concatenate(Y),epochs=6)
    p=predict(m,D[test]["crops"])[:,1]; np.save(f"pcnn_{test}.npy",p)
    print(test,"trained on",sum(len(y) for y in Y),"crops in",round(time.time()-t),"s",flush=True)
