"""Replay page: one self-contained HTML file that plays a fused recording.

Panels: every camera (measurement dot, fused prediction with its uncertainty ring, arrow to the edge when the fused
track is outside that camera's field of view), the common sky plane (all field-of-view outlines, every sensor's
measurements, the fused track) and a timeline showing which sensor sees the target when. Needs `fuse_tracks` first.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .schema import Recording, TrackStream
from .track.fuse import _basis

_COL = {"ev1": "#d9534f", "rgb1": "#3b82f6", "ir1": "#e08a00", "rad1": "#7c3aed"}


def _clean(a, nd=2):
    a = np.asarray(a, float)
    return [None if not np.isfinite(v) else round(float(v), nd) for v in a.ravel()]


def build_payload(rec: Recording, rate_hz=20.0):
    F = rec.fused
    if F is None:
        raise ValueError("run fuse_tracks before write_replay")
    t = (F.t_ns - F.t_ns[0]) / 1e9
    step = max(1, int(round(100.0 / rate_hz)))
    idx = np.arange(0, len(t), step)
    tg = F.t_ns[idx] / 1e9
    c = F.los.mean(axis=0); c /= np.linalg.norm(c)
    e1, e2 = _basis(c)

    def sky(d):
        den = d @ c
        return np.degrees(np.column_stack([d @ e1 / den, d @ e2 / den]))

    sensors = []
    for sid in F.used:
        S = rec.streams[sid]
        ts = S.t_aligned_ns / 1e9
        j = np.clip(np.searchsorted(ts, tg), 1, len(ts) - 1)
        j = np.where(np.abs(ts[j - 1] - tg) < np.abs(ts[j] - tg), j - 1, j)
        seen = F.seen_by[sid][idx]
        from .registry import DRIVERS
        d_s = DRIVERS[S.driver]().los(S)
        d_ref = (S.pose.R.T @ d_s[j].T).T
        m_sky = sky(d_ref); m_sky[~seen] = np.nan
        item = {"id": sid, "color": _COL.get(sid, "#555"), "seen": [int(x) for x in seen], "sky_meas": [_clean(r, 3) for r in m_sky]}
        if S.intrinsics is not None:
            K = S.intrinsics
            uv = S.data["uv"][j].copy(); uv[~seen] = np.nan
            pu, ps, inside = F.pixels_in(rec, sid)
            pu, ps, inside = pu[idx], ps[idx], inside[idx]
            item.update({"w": K.width, "h": K.height, "meas": [_clean(r, 1) for r in uv], "pred": [_clean(r, 1) for r in pu],
                         "pred_std": _clean(ps, 2), "inside": [int(x) for x in inside]})
            cs = np.array([[0, 0], [K.width, 0], [K.width, K.height], [0, K.height]], float)
            edge = np.vstack([np.linspace(cs[i], cs[(i + 1) % 4], 12, endpoint=False) for i in range(4)])
            rays = K.ray(edge)
            item["fov"] = [_clean(r, 2) for r in sky((S.pose.R.T @ rays.T).T)]
        sensors.append(item)
    return {"t": _clean(tg - tg[0], 3), "fused_sky": [_clean(r, 3) for r in sky(F.los[idx])],
            "fused_std_mrad": _clean(F.std_mrad[idx], 3), "sensors": sensors, "rate_hz": rate_hz}


def write_replay(rec: Recording, path, rate_hz=20.0, title="sensync replay"):
    payload = build_payload(rec, rate_hz)
    html = _HTML.replace("__TITLE__", title).replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    Path(path).write_text(html, encoding="utf-8")
    return Path(path)


_HTML = r"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;color:#222;background:#fafafa}
h1{font-size:18px;margin:0 0 8px}.row{display:flex;flex-wrap:wrap;gap:12px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px}
.card h2{font-size:13px;margin:0 0 4px}canvas{display:block}
.ctl{display:flex;gap:10px;align-items:center;margin:10px 0}.ctl input[type=range]{flex:1}
button{padding:4px 12px}small{color:#666}.leg span{display:inline-block;margin-right:12px;font-size:12px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}
</style></head><body><h1>__TITLE__</h1>
<div class="leg"><span><i class="dot" style="background:#111"></i>ölçüm (sensörün kendi tespiti)</span>
<span><i class="dot" style="background:#16a34a"></i>füzyon izi / tahmin (halka = belirsizlik)</span>
<span>ok = füzyon izi bu sensörün görüş alanı dışında</span></div>
<div class="ctl"><button id="play">▶ Oynat</button><input id="sl" type="range" min="0" value="0"><span id="tt"></span>
<select id="sp"><option value="1">1×</option><option value="0.25">0,25×</option><option value="4">4×</option></select></div>
<div class="row" id="cams"></div>
<div class="row"><div class="card"><h2>Ortak gökyüzü düzlemi (derece) — tüm görüş alanları, tüm ölçümler, füzyon izi</h2><canvas id="sky" width="520" height="400"></canvas></div>
<div class="card"><h2>Kim görüyor? (zaman çizelgesi)</h2><canvas id="tl" width="520" height="400"></canvas></div></div>
<script>
const D=__DATA__;const N=D.t.length;let k=0,playing=false,last=0;
const sl=document.getElementById('sl');sl.max=N-1;
const cams=D.sensors.filter(s=>s.w);const cv={};
for(const s of cams){const d=document.createElement('div');d.className='card';
 const sc=Math.min(1,380/s.w);d.innerHTML='<h2 style="color:'+s.color+'">'+s.id+' ('+s.w+'×'+s.h+')</h2>';
 const c=document.createElement('canvas');c.width=Math.round(s.w*sc);c.height=Math.round(s.h*sc);d.appendChild(c);
 const st=document.createElement('small');d.appendChild(st);document.getElementById('cams').appendChild(d);cv[s.id]={c,sc,st,x:c.getContext('2d')};}
// sky extents
let xs=[],ys=[];for(const r of D.fused_sky){if(r[0]!=null){xs.push(r[0]);ys.push(r[1]);}}
for(const s of cams)for(const p of s.fov){xs.push(p[0]);ys.push(p[1]);}
const pad=1.0,x0=Math.min(...xs)-pad,x1=Math.max(...xs)+pad,y0=Math.min(...ys)-pad,y1=Math.max(...ys)+pad;
const sk=document.getElementById('sky'),sx=sk.getContext('2d');
const SX=v=>(v-x0)/(x1-x0)*sk.width,SY=v=>(v-y0)/(y1-y0)*sk.height;
function skyDraw(){sx.clearRect(0,0,sk.width,sk.height);sx.lineWidth=1;
 for(const s of cams){sx.strokeStyle=s.color;sx.globalAlpha=.7;sx.beginPath();s.fov.forEach((p,i)=>i?sx.lineTo(SX(p[0]),SY(p[1])):sx.moveTo(SX(p[0]),SY(p[1])));sx.closePath();sx.stroke();}
 sx.globalAlpha=1;sx.strokeStyle='#16a34a';sx.beginPath();let on=false;
 for(let i=0;i<=k;i++){const p=D.fused_sky[i];if(p[0]==null)continue;on?sx.lineTo(SX(p[0]),SY(p[1])):sx.moveTo(SX(p[0]),SY(p[1]));on=true;}sx.stroke();
 for(const s of D.sensors){const p=s.sky_meas[k];if(p[0]!=null){sx.fillStyle=s.color;sx.beginPath();sx.arc(SX(p[0]),SY(p[1]),3.5,0,7);sx.fill();}}
 const f=D.fused_sky[k];if(f[0]!=null){sx.strokeStyle='#16a34a';sx.lineWidth=2;sx.beginPath();sx.arc(SX(f[0]),SY(f[1]),Math.max(5,D.fused_std_mrad[k]*1e-3*57.3/(x1-x0)*sk.width),0,7);sx.stroke();}}
const tl=document.getElementById('tl'),tx=tl.getContext('2d');
function tlDraw(){tx.clearRect(0,0,tl.width,tl.height);const h=40,left=60;
 D.sensors.forEach((s,i)=>{const y=20+i*(h+14);tx.fillStyle='#333';tx.font='12px system-ui';tx.fillText(s.id,6,y+h/2+4);
  tx.fillStyle='#eee';tx.fillRect(left,y,tl.width-left-8,h);tx.fillStyle=s.color;
  for(let j=0;j<N;j++)if(s.seen[j]){const x=left+j/(N-1)*(tl.width-left-8);tx.fillRect(x,y,Math.max(1,(tl.width-left-8)/N),h);}});
 const x=left+k/(N-1)*(tl.width-left-8);tx.strokeStyle='#000';tx.beginPath();tx.moveTo(x,6);tx.lineTo(x,tl.height-6);tx.stroke();
 const any=D.sensors.some(s=>s.seen[k]);tx.fillStyle=any?'#16a34a':'#b91c1c';tx.font='13px system-ui';
 tx.fillText(any?'iz en az bir sensörce görülüyor':'HİÇBİR SENSÖR GÖRMÜYOR — iz tahmin (belirsizlik büyür)',left,tl.height-14);}
function camDraw(s){const {c,sc,x,st}=cv[s.id];x.clearRect(0,0,c.width,c.height);x.fillStyle='#f3f4f6';x.fillRect(0,0,c.width,c.height);
 const p=s.pred[k*2],q=s.pred[k*2+1],m=[s.meas[k*2],s.meas[k*2+1]],inside=s.inside[k];
 if(p!=null){const r=Math.max(4,s.pred_std[k]*sc);
  if(inside){x.strokeStyle='#16a34a';x.lineWidth=2;x.beginPath();x.arc(p*sc,q*sc,r,0,7);x.stroke();}
  else{const cx=c.width/2,cy=c.height/2,a=Math.atan2(q*sc-cy,p*sc-cx);x.fillStyle='#16a34a';x.beginPath();
   const ex=cx+Math.cos(a)*(Math.min(c.width,c.height)/2-14),ey=cy+Math.sin(a)*(Math.min(c.width,c.height)/2-14);
   x.moveTo(ex+Math.cos(a)*12,ey+Math.sin(a)*12);x.lineTo(ex+Math.cos(a+2.4)*10,ey+Math.sin(a+2.4)*10);x.lineTo(ex+Math.cos(a-2.4)*10,ey+Math.sin(a-2.4)*10);x.fill();}}
 if(m[0]!=null){x.fillStyle='#111';x.beginPath();x.arc(m[0]*sc,m[1]*sc,3,0,7);x.fill();}
 st.textContent=m[0]!=null?'görüyor':(inside?'görüş alanında ama tespit yok':'görüş alanı dışında (füzyon izi yönü: ok)');}
function draw(){sl.value=k;document.getElementById('tt').textContent=D.t[k].toFixed(1)+' s / '+D.t[N-1].toFixed(1)+' s';
 for(const s of cams)camDraw(s);skyDraw();tlDraw();}
sl.oninput=()=>{k=+sl.value;draw();};
document.getElementById('play').onclick=function(){playing=!playing;this.textContent=playing?'⏸ Durdur':'▶ Oynat';last=performance.now();if(playing)requestAnimationFrame(loop);};
function loop(now){if(!playing)return;const sp=+document.getElementById('sp').value;const adv=(now-last)/1000*D.rate_hz*sp;
 if(adv>=1){k=(k+Math.floor(adv))%N;last=now;draw();}requestAnimationFrame(loop);}
draw();
</script></body></html>
"""
