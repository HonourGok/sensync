"""Live demo: break a camera while the system runs, compare ordinary fusion with the learned fault-robust fusion.

  python demo.py --prep demo_data --weights WEIGHTS                 # opens http://127.0.0.1:8080
  python demo.py --prep demo_data --weights WEIGHTS --record out.mp4 # scripted recording (fallback)

Every box is computed live by the detectors on the faulted images. Nothing in the loop reads labels.
Orange = ordinary mid fusion (mid_aux). Green = learned fusion (learned/, `full`); if a camera is frozen or gives no signal,
the health check hands over to the detector of the other camera. Both thresholds: learned/demo_gate.json (validation only).
"""
import argparse
import glob
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from corrupt import apply
from run_experts import IR_H, IR_W, STRIDE, Experts, _norm, decode, image_stats, load

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = {"ir": ["ok", "black", "noise", "blur", "freeze", "lowcontrast"], "rgb": ["ok", "black", "fog", "blur", "freeze", "shift"]}
S_MEAN, S_STD = np.array([90, 40, 6, 0.3, 2.5], np.float32), np.array([50, 25, 2, 0.8, 1.5], np.float32)   # as in learned/dataset.py
TR = {"ok": "Sağlam", "black": "Karart", "noise": "Gürültü", "blur": "Bulanıklaştır", "freeze": "Dondur",
      "lowcontrast": "Kontrastı düşür", "fog": "Sis", "shift": "Kamerayı kaydır"}
EXP = {"ir": "yalnız termal", "rgb": "yalnız görünür", "learned": "öğrenen füzyon"}
USE = [1, 2, 3]
W, H, TOP, BOT = 1280, 512, 44, 96            # two 640x512 panels


def font(size):
    for p in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def center_box(M, b):
    c = M @ np.array([b[0] + b[2] / 2, b[1] + b[3] / 2, 1.0])
    s = np.sqrt(abs(np.linalg.det(M[:2, :2])))
    c = c[:2] / c[2]
    return np.array([c[0] - b[2] * s / 2, c[1] - b[3] * s / 2, b[2] * s, b[3] * s, b[4]])


class System:
    def __init__(self, prep, weights):
        self.prep, self.ex = prep, Experts(weights, ("ir", "rgb", "mid_aux", "learned"))
        self.health_cfg = json.load(open(os.path.join(HERE, "gate.json")))["health"]
        self.g = json.load(open(os.path.join(HERE, "learned", "demo_gate.json")))
        self.maps = {k: np.array(v["matrix"], float) for k, v in json.load(open(f"{weights}/align_selfcal.json"))["maps"].items()}
        self.seqs = sorted(os.path.basename(p) for p in glob.glob(f"{prep}/frames/*"))
        self.state = {"ir": "ok", "rgb": "ok", "seq": self.seqs[0], "i": 0, "pause": False}
        self.fonts = {s: font(s) for s in (15, 18, 22)}
        self.reset()

    def reset(self):
        self.prev, self.frozen = {}, {}
        self.n = len(glob.glob(f"{self.prep}/frames/{self.state['seq']}/*_ir.jpg"))

    def sense(self, i):
        """Images the two cameras deliver now, including the selected faults."""
        ir, rgb = load(self.prep, self.state["seq"], i * STRIDE)
        for s in ("ir", "rgb"):
            m = self.state[s]
            if m == "freeze":
                self.frozen.setdefault(s, self.prev.get(s, ir if s == "ir" else rgb))
                ir, rgb = (self.frozen[s], rgb) if s == "ir" else (ir, self.frozen[s])
            else:
                self.frozen.pop(s, None)
                if m != "ok":
                    ir, rgb = apply(f"{s}_{m}", ir, rgb, i)
        return {"ir": ir, "rgb": rgb}

    def health(self, s, x):
        c = self.health_cfg[s]
        v = np.array(x)[USE]
        dev = np.max(np.maximum(np.maximum(np.array(c["lo"]) - v, v - np.array(c["hi"])), 0) / np.array(c["w"]))
        if x[4] < 0.05:
            return "DONMUŞ", True
        if x[0] < 10 and x[1] < 5:
            return "SİNYAL YOK", True
        return ("BOZUK" if dev >= 0.5 else "SAĞLAM"), False

    def learned(self, ir, rgb, M, stats):
        """Best box of the IR head and of the RGB head, both on the IR grid."""
        w = cv2.warpPerspective(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), M, (IR_W, IR_H), flags=cv2.INTER_LINEAR)
        r = self.ex.m["learned"]([_norm(cv2.cvtColor(ir, cv2.COLOR_GRAY2RGB))[None], _norm(w)[None],
                                  ((np.array(stats, np.float32) - S_MEAN) / S_STD)[None]])
        return [decode({k: torch.from_numpy(np.array(r[h + i])) for i, k in enumerate(("hm", "wh", "reg"))}, 1)[0, 0].numpy() for h in (0, 3)]

    def step(self):
        i, seq = self.state["i"], self.state["seq"]
        im = self.sense(i)
        t0 = time.time()
        M = self.maps[seq]
        inv = np.linalg.inv(M)
        x = {s: image_stats(im[s], self.prev.get(s, np.roll(im[s], 1, 1))) for s in ("ir", "rgb")}
        h = {s: self.health(s, x[s]) for s in x}
        dead = {s for s in h if h[s][1]}
        e, box, score = "none", None, 0.0
        if not dead:
            a, b = self.learned(im["ir"], im["rgb"], M, [x["ir"], x["rgb"]])
            e, box, score = "learned", (a, center_box(inv, b)), max(a[4], b[4])
        elif dead == {"ir"}:
            b = self.ex.rgb(im["rgb"])[0]
            e, box, score = "rgb", (center_box(M, b), b), b[4]
        elif dead == {"rgb"}:
            a = self.ex.ir(im["ir"])[0]
            e, box, score = "ir", (a, center_box(inv, a)), a[4]
        ms = (time.time() - t0) * 1e3                                          # the proposed system only
        s = float(np.clip(score, 1e-3, 1 - 1e-3))
        p = 0.0 if e == "none" else 1 / (1 + np.exp(-(self.g["coef"] * np.log(s / (1 - s)) + self.g["intercept"])))
        m = self.ex.fused(im["ir"], im["rgb"], M)[0]
        self.prev = im
        r = {"im": im, "health": h, "gate": (e, p), "fusion": float(m[4]), "ms": ms, "score": float(score),
             "gate_box": box if e != "none" and score >= self.g["threshold"] else None,
             "fusion_box": (m, center_box(inv, m)) if m[4] >= self.g["threshold_mid_aux"] else None}
        self.state["i"] = (i + 1) % self.n
        return r

    def draw(self, r, caption=""):
        a = cv2.cvtColor(r["im"]["ir"], cv2.COLOR_GRAY2BGR)
        k = 640 / 960                                                          # RGB 960x540 -> 640x360, centred
        b = np.full((512, 640, 3), 24, np.uint8)
        b[76:436] = cv2.resize(r["im"]["rgb"], (640, 360), interpolation=cv2.INTER_AREA)

        def rect(im, bx, col, off=0, s=1.0, pad=0):
            x, y, w, h = [v * s for v in bx[:4]]
            cv2.rectangle(im, (int(x - pad), int(y - pad + off)), (int(x + w + pad), int(y + h + pad + off)), col, 2, cv2.LINE_AA)
        for key, col, pad in (("fusion_box", (0, 140, 255), 7), ("gate_box", (90, 230, 90), 2)):
            if r[key]:
                rect(a, r[key][0], col, pad=pad)
                rect(b, r[key][1], col, 76, k, pad)
        c = np.full((TOP + H + BOT, W, 3), 24, np.uint8)
        c[TOP:TOP + H, :640], c[TOP:TOP + H, 640:] = a, b
        im = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
        g = ImageDraw.Draw(im)
        color = {"SAĞLAM": (120, 220, 120), "BOZUK": (255, 190, 70)}
        for x, s, name in ((12, "ir", "Termal kamera"), (652, "rgb", "Görünür kamera")):
            t = r["health"][s][0]
            g.text((x, 10), name, font=self.fonts[22], fill=(235, 235, 235))
            g.text((x + 200, 13), t, font=self.fonts[18], fill=color.get(t, (255, 100, 100)))
        y = TOP + H + 10
        f = f"hedef bulundu, skor {r['fusion']:.2f}" if r["fusion_box"] else f"HEDEF YOK, skor {r['fusion']:.2f}"
        e, p = r["gate"]
        q = f"hedef bulundu, güven %{min(99, 100 * p):.0f}, kaynak: {EXP[e]}" if r["gate_box"] else "HEDEF YOK (güvenilir kanıt bulunamadı)"
        g.text((12, y), "Sıradan füzyon:", font=self.fonts[18], fill=(255, 150, 40))
        g.text((190, y), f, font=self.fonts[18], fill=(235, 235, 235))
        g.text((12, y + 28), "Öğrenen füzyon:", font=self.fonts[18], fill=(110, 235, 110))
        g.text((190, y + 28), q, font=self.fonts[18], fill=(235, 235, 235))
        g.text((12, y + 60), caption or f"{self.state['seq']}   {r['ms']:.0f} ms/kare (işlemci)", font=self.fonts[15], fill=(170, 170, 170))
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


PAGE = """<!doctype html><html lang=tr><meta charset=utf-8><title>SenSync canlı demo</title><style>
body{background:#181818;color:#eee;font:16px system-ui,sans-serif;margin:16px;max-width:1280px}img{width:100%%;display:block}
.r{margin:10px 0;display:flex;gap:8px;flex-wrap:wrap;align-items:center}.r b{width:150px}button{background:#333;color:#eee;border:1px solid #555;
border-radius:6px;padding:8px 14px;font:inherit;cursor:pointer}button.on{background:#2d6cdf;border-color:#2d6cdf}</style>
<img id=v alt="Canlı görüntü"><div id=c></div><script>
const M=%s,T=%s,S=%s;let st={};
async function set(k,v){st=await(await fetch('/set?k='+k+'&v='+encodeURIComponent(v),{method:'POST'})).json();draw()}
function row(n,k,vs,t){const d=document.createElement('div');d.className='r';const b=document.createElement('b');b.textContent=n;d.append(b);
for(const v of vs){const e=document.createElement('button');e.textContent=t(v);if(String(st[k])===String(v))e.className='on';e.onclick=()=>set(k,v);d.append(e)}return d}
function draw(){const c=document.getElementById('c');c.replaceChildren(row('Termal','ir',M.ir,v=>T[v]),row('Görünür','rgb',M.rgb,v=>T[v]),
row('Kayıt','seq',S,v=>v.slice(0,15)),row('Oynatma','pause',['false','true'],v=>v=='true'?'Durdur':'Oynat'))}
async function loop(){for(;;){try{const b=await(await fetch('/frame')).blob();const u=URL.createObjectURL(b),i=document.getElementById('v');
i.onload=()=>URL.revokeObjectURL(u);i.src=u}catch(e){await new Promise(r=>setTimeout(r,500))}await new Promise(r=>setTimeout(r,60))}}
set('','').then(loop)</script></html>"""


def serve(sy, port):
    lock, last = threading.Lock(), {"jpg": b""}

    def loop():
        while True:
            t = time.time()
            if not (sy.state["pause"] and last["jpg"]):
                with lock:
                    last["jpg"] = cv2.imencode(".jpg", sy.draw(sy.step()), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
            time.sleep(max(0.01, STRIDE / 20 - (time.time() - t)))              # video is 20 fps, every 3rd frame kept

    class Hd(BaseHTTPRequestHandler):
        def out(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.out((PAGE % (json.dumps(MODES), json.dumps(TR), json.dumps(sy.seqs))).encode(), "text/html; charset=utf-8")
            elif self.path == "/frame":
                self.out(last["jpg"], "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            from urllib.parse import parse_qs, urlparse
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            k, v = q.get("k"), q.get("v")
            with lock:
                if k in MODES and v in MODES[k]:
                    sy.state[k] = v
                elif k == "pause":
                    sy.state["pause"] = v == "true"
                elif k == "seq" and v in sy.seqs:
                    sy.state.update(seq=v, i=0)
                    sy.reset()
            self.out(json.dumps(sy.state).encode(), "application/json")

        def log_message(self, *a):
            pass
    threading.Thread(target=loop, daemon=True).start()
    print(f"http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Hd).serve_forever()


SCRIPT = [("ok", "ok", "1. İki kamera da sağlam"), ("noise", "ok", "2. Termal kamera gürültülü"), ("blur", "ok", "3. Termal kamera bulanık"),
          ("black", "ok", "4. Termal kamera karardı"), ("ok", "ok", "Termal geri geldi"),
          ("freeze", "ok", "5. Termal görüntü dondu: eski görüntüde sahte hedef var"), ("ok", "black", "6. Görünür kamera karardı"),
          ("ok", "shift", "7. Görünür kamera yerinden oynadı"), ("black", "black", "8. Sınır: iki kamera da karanlık, sistem hedef uydurmuyor")]


def record(sy, path, seq, natural):
    vw, n = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20 / STRIDE, (W, TOP + H + BOT)), 0
    sy.state.update(seq=seq, i=0)
    sy.reset()
    for ir, rgb, cap in SCRIPT:
        sy.state.update(ir=ir, rgb=rgb)
        for _ in range(22):
            vw.write(sy.draw(sy.step(), cap))
            n += 1
    if natural:
        sy.state.update(seq=natural, i=0, ir="ok", rgb="ok")
        sy.reset()
        for _ in range(60):
            vw.write(sy.draw(sy.step(), "9. Yapay bozulma yok: hedef termalde zor seçiliyor (gerçek kayıt)"))
            n += 1
    vw.release()
    print("frames", n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--record")
    ap.add_argument("--seq", default="20190926_111509_1_5")
    ap.add_argument("--natural", default="20190925_124000_1_5")
    a = ap.parse_args()
    s = System(a.prep, a.weights)
    record(s, a.record, a.seq, a.natural) if a.record else serve(s, a.port)
