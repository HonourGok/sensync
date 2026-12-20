"""Small CNN on 32x32 candidate crops (RGB + frame-difference channel). CPU, torch."""
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(2)
class Net(nn.Module):
    def __init__(s, cin=4, ncls=2):
        super().__init__()
        c=lambda i,o:nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU())
        s.f=nn.Sequential(c(cin,24),c(24,24),nn.MaxPool2d(2),c(24,48),c(48,48),nn.MaxPool2d(2),c(48,64),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        s.h=nn.Linear(64,ncls)
    def forward(s,x): return s.h(s.f(x))
def prep(cr): return torch.from_numpy(cr.astype(np.float32).transpose(0,3,1,2)/255.0)
def train(cr,y,ncls=2,epochs=6,bs=256,seed=0,weights=None,aug=True):
    torch.manual_seed(seed); m=Net(cr.shape[-1],ncls); opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-4)
    X=prep(cr); Y=torch.from_numpy(y.astype(np.int64)); n=len(Y)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=epochs*((n+bs-1)//bs))
    lossf=nn.CrossEntropyLoss(weight=None if weights is None else torch.tensor(weights,dtype=torch.float32))
    for ep in range(epochs):
        m.train(); perm=torch.randperm(n)
        for i in range(0,n,bs):
            j=perm[i:i+bs]; xb=X[j]
            if aug:
                if np.random.rand()<0.5: xb=xb.flip(3)
                if np.random.rand()<0.5: xb=xb.flip(2)
                k=np.random.randint(4); xb=torch.rot90(xb,k,(2,3))
            loss=lossf(m(xb),Y[j]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m
@torch.no_grad()
def predict(m,cr,bs=2048):
    m.eval(); out=[]
    for i in range(0,len(cr),bs): out.append(torch.softmax(m(prep(cr[i:i+bs])),1).numpy())
    return np.concatenate(out)
