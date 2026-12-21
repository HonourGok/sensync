# sensync + MMAUD görüntü/radar drone tespiti ve izleme

> **English summary.** This repository contains (1) **sensync**, a sensor-agnostic Python package for multi-sensor
> time alignment, spatial (rotation) alignment, multi-target tracking and label generation; (2) experiment code applying it to
> the **MMAUD** anti-UAV dataset (fisheye image + radar + Leica ground truth) for drone detection, image/radar fusion and tracking;
> and (3) a small trained **drone detector CNN** (65,554 parameters) with a run script. Only code and small result files are included.
> **The MMAUD dataset is NOT included**; it is licensed for academic research use only and must be obtained from its authors.
> All numbers below are copied from `sensync/FINDINGS.md`, `model/README.md` and the JSON result files in `experiments/`.

## İçerik

| Klasör | Ne var |
|---|---|
| `sensync/` | Sensör türünden bağımsız çok sensörlü kayıt hizalama paketi: zaman hizalama (çapraz korelasyon, çok kanallı `linear_map`, saat kayması/drift, çevrim kapanışı), uzamsal hizalama (Kabsch), çok hedefli izleme (`associate_tracks`, kamera hareketi `stabilize`), etiket üretimi/doldurma, kanonik dışa aktarım. Testler `sensync/tests/`, kıyaslama betikleri `sensync/bench/`, ayrıntılı ölçümler `sensync/FINDINGS.md`. |
| `experiments/mmaud_v1/` | MMAUD V1 (5 dizi: Avata, M300, Mavic2, Mavic3, Pham4): radar zaman/uzay hizalama, sensync ile GT'den görüntü etiketi üretimi, aday üretimi + CNN tespit, radar füzyonu, izleme ve 1 s ileri kestirim. Sonuç JSON'ları ve iz çıktıları (`track_*.csv`). |
| `experiments/mmaud_v2/` | MMAUD V2/V3 oturumları (m300s1, m300s2, m30s1, m30s2, p4s2): aynı hat, başka yer/gün; alan aktarımı deneyleri. |
| `experiments/antiuav_fusion/` | **Anti-UAV RGB-T görünür + termal kamera füzyonu ile dron tespiti** (TUSAŞ projesi ana deneyi): sensync ile etiketsiz RGB→IR geometrik hizalama, ResNet-18 tespit modelleri (yalnız IR, erken/orta/geç füzyon, RGB yardımcı hedef, komşu kare). Özet: `YAPILANLAR.md`; tablolar: `RESULTS_v1.md`, `RESULTS_v2.md`. |
| `experiments/radar_learn/` | Radar özniteliklerinden öğrenme deneyi betikleri (`build.py`, `evaluate.py`). |
| `model/` | Eğitilmiş drone dedektörü `drone_cnn.pt`, çalıştırma (`run_model.py`), eğitim (`train_final.py`), model notu (`model/README.md`) ve demo videosu. |

## Anti-UAV RGB-T kamera füzyonu (`experiments/antiuav_fusion/YAPILANLAR.md`)

- Yeni sensync modülü `align/image_map.py`: RGB→IR dönüşümü (RANSAC, CV ile tür seçimi), zamanla değişen kayma izleme, **etiketsiz öz-kalibrasyon**; 18 test.
- Hizalama (resmi test, IR pikseli): düz yeniden boyutlandırma 45,9 px → etiketsiz öz-kalibrasyon + nedensel izleme, gerçek dedektörlerle 5,3 px.
- Tespit (resmi test, 28.511 kare, AP50): yalnız IR 0,896; orta füzyon 0,906; **orta füzyon + RGB kendi etiketi 0,909** (ideal hizalamayla 0,918). Erken füzyon / komşu kare yanlış alarmı %12,9 → %9,9'a indiriyor.

## sensync — ölçülen başlıca sonuçlar (`sensync/FINDINGS.md`)

- **MMAUD V1 radar zamanı:** `radar_enhance_pcl` ~3,5 s nokta biriktiriyor; nokta yaşından GT'siz düzeltme ile kalan kayma +0,4 s (ham +0,9/+1,7 s), inlier 573→736/736, 547→720/856.
- **OctoSense (gerçek, eşzamanlı olduğu belirtilen kayıt):** IMU → olay aktivitesi +16 ms, peak_r 0,96; enjekte edilen +0,37 / −1,2 / +2,5 / −6,0 s ofsetler ±3 ms hatayla geri kazanıldı.
- **MM-AntiUAV (çok hedefli termal):** dedektör F1 0,88–0,96; izleyici σ=3 px / coast=1 s ile ayrılmış videolarda IDF1 ortalaması 0,67→0,81.
- **Saat kayması (sentetik stres):** kameralarda uç hata ortancası 29,6 ms (kayma kapalı) → 7,4 ms; yeniden ölçümde 6,5 ms (≤5 ms hedefi tutmadı). Eski 8 senaryoda yanlış kabul 0.
- Toplam 111 test geçti (FINDINGS Adım 8.6).

## MMAUD görüntü + radar deneyleri

**Radar ↔ GT hizalama** (`experiments/mmaud_v1/align_radar.json`, ortanca 3B hata, m; ham zaman → nokta yaşı düzeltmesi):

| Dizi | Ham | Yaş düzeltmeli |
|---|---|---|
| Avata | 0,185 | 0,101 |
| M300 | 0,422 | 0,234 |
| Mavic2 | 0,147 | 0,134 |
| Mavic3 | 0,266 | 0,217 |
| Pham4 | 0,294 | 0,216 |

**Yalnız radar izi, ortanca 3B hata (m)** — sensync zaman hizalaması vs ham zaman (`experiments/mmaud_v1/track_results.json`):
Avata 0,113 / 0,515; M300 0,263 / 0,878; Mavic2 0,088 / 0,298; Mavic3 0,292 / 0,917; Pham4 0,199 / 0,755.

**Tespit (AP, `model/README.md`):**

| Ayar | Tespit AP |
|---|---|
| V1, bir-dizi-dışarıda, yalnız görüntü | 0,509 (5 dizi ortalaması) |
| V1, aynı + radar füzyonu (sensync zamanı) | 0,544; radarlı karelerde 0,390 → 0,553 |
| Yalnız V1 ile eğitilip V2/V3'te test (başka yer ve gün) | 0,17–0,32 (görüntü); radar füzyonu radarlı 4/4 oturumda artırıyor |
| V1 + diğer V2 oturumlarıyla eğitilip m300s1 / m300s2'de test | 0,27 / 0,31 (yalnız V1 ile 0,17 / 0,18) |

Ayrıntılı sayılar: `experiments/mmaud_v1/*_results*.json`, `experiments/mmaud_v2/det_v2_A.json`, `track_v2_*.json`, `cls_results*.json`.

Not: `track_*.csv` dosyalarından yer gerçeği sütunları (`gt_x`, `gt_y`, `gt_z`) veri seti lisansı nedeniyle çıkarıldı; GT'den üretilen kare etiketleri (`lab_*.json`, `labels_*.json`) depoda yok, `make_labels.py` / `v2_cam.py` ile yeniden üretilir.

## Eğitilmiş model (`model/`)

Küçük CNN (5 evrişim katmanı, 65.554 parametre, 270 KB), giriş 32×32 kırpıntı = BGR + kare farkı kanalı. Adaylar klasik bir aşamadan gelir
(black-hat + statik arka plan çıkarma + kare farkı), CNN puanlar, karede 0,5 üstündeki en iyi aday tespittir, sabit hızlı Kalman filtresi izler ve 1 s ileri kestirir.
Eğitim: 81.945 kırpıntı, 9.834 drone (MMAUD V1 5 dizi + V2/V3 5 oturum), CPU, 6 epok. Bu son modelin kendi ayrılmış testi yoktur; yukarıdaki AP'ler doğrulama koşularındandır.
Sınırlar: uzak (<5 px) dronlar tespit edilmez; drone türü sınıflandırması modelde yok. `model/demo_out/demo_pham4.mp4` eğitim verisinden (Pham4) bir gösterimdir, test sonucu değildir.

## Çalıştırma

```bash
pip install -e sensync            # numpy, scipy, ... (bkz. sensync/pyproject.toml)
python -m pytest sensync/tests -q # sensync testleri (~5 dk)
python model/run_model.py <frames_dir>   # kare dosya adları = saniye cinsinden zaman damgası -> detections.csv, demo.mp4
```

`experiments/` altındaki betikler MMAUD verisini ve ara dosyaları (`data/`, `imgL/`, `cand_*.npz` vb.) bekler; bazı betiklerde
yazarın çalışma ortamına ait mutlak yollar (`/home/claude/...`) vardır, kendi ortamınıza göre düzenleyin.

## Veri seti

**MMAUD veri seti (görüntüler, radar, rosbag'ler, Leica yer gerçeği) bu depoda YOKTUR.** Veri seti lisansı gereği yalnız akademik araştırma
amaçlı kullanılabilir; verinin kendisini ilgili yazarlardan edinin. Bu depodaki deney sonuçları ve demo görselleri bu veriden türetilmiştir ve
aynı akademik araştırma kapsamında paylaşılmaktadır.

## Lisans

Henüz lisans seçilmedi.
