import json, cv2, numpy as np, sys
from v2common import V2
tiles=[]; rng=np.random.default_rng(1)
for s in sys.argv[1:]:
    L=[l for l in json.load(open(f"lab_{s}.json")) if l["vis"] and l["block"]%2==1]
    for l in rng.choice(L,min(8,len(L)),replace=False):
        im=cv2.imread(f"{V2}/{s}/img/{l['img']}"); u,v=int(l["u"]),int(l["v"]); h=max(int(l["size"]),6)
        pad=cv2.copyMakeBorder(im,100,100,100,100,cv2.BORDER_CONSTANT); c=pad[v:v+200,u:u+200].copy()
        cv2.rectangle(c,(100-h,100-h),(100+h,100+h),(0,0,255),1); cv2.putText(c,f"{s} {l['range']:.0f}m",(3,14),0,0.45,(0,255,0),1); tiles.append(c)
while len(tiles)%8: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite("label_check.jpg",np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)]))
