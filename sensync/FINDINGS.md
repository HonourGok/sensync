# Gerçek veri bulguları (adım adım kayıt)

Kural: her adım tarihli, ölçüm sayılarıyla; yanlış çıkan sonuçlar silinmez, "DÜZELTME" ile işaretlenir.
Eşikler/parametreler hangi veride seçildiyse orada yazılır (aynı veride ölçülen sayılar iyimserdir).

## Adım 1 — MMAUD V1 (radar + Leica yer gerçeği), Mavic2/Mavic3 (2026-11-27)
- Okuyucu `npy_folder`, sürücü `position_3d`, `radar_detect`; radar→GT sert dönüşümü iki dizide tutarlı (163,2° / 163,7°).
- Radar hedefi taramaların %19 (Mavic2) / %30'unda (Mavic3) görebiliyor: neden dedektör değil, dikey görüş alanı (~+14°) ve drone'un 40–48° yüksekte olması.
- Statik harita: genel kalıcılık yavaş hedefi siliyor → blok tabanlı varsayılan (Mavic2 doğru tespit 383→622).
- **DÜZELTME:** "kayma zamanla değişiyor / parçalı saat modeli" sonucu yanlıştı (açı sıkıştırması + biriken bulut). Gerçek neden: `radar_enhance_pcl` ~3,5 s nokta biriktiriyor,
  ardışık taramaların %64–66'sı aynı içerik. Nokta yaşından GT'siz düzeltme: kalan kayma +0,4 s (ham +0,9/+1,7 s), inlier 573→736/736, 547→720/856.
- Kalan ~0,4 s'nin kaynağı ayrılamıyor (GT Leica+bag zamanı mı, radar iletimi mi).
- Yalnız radar varken mutlak ofset kestirilemez; 5 görüntü ve LOS açısal hız korelasyonu bu veride işe yaramadı.

## Adım 2 — OctoSense (HF `Voxel51/OctoSense`, tekne kaydı `boat__sess1__rosbag2_2025_11_20-11_10_39.mcap`, 717 MB, 54,5 s, MIT lisans) (2026-11-27)
Sensörler: RGB (H.264, 10 Hz), IR FLIR A35 (50 Hz), olay kamerası (100 Hz birikmiş olay görüntüsü, PNG), Ouster LiDAR 10 Hz, VectorNav IMU 400 Hz, GPS 5 Hz. Okuma: `mcap` + `mcap-protobuf-support` (IMU/GPS hızı JSON), video `cv2`.
Zaman damgası denetimi (log zamanı):
- IMU 400,0 Hz (dt 2,5 ms), olay 100 Hz (dt tam 10,0 ms), GPS 5 Hz, LiDAR dt 90,7–101,4 ms (gerçek jitter), IR 50 Hz dt 16,4–23,7 ms (gerçek jitter).
- **RGB:** log dt tam 100,000 ms (nominal ızgara) ve başlık zamanları 545 karede aynı (tek değer). Bu MCAP paketlemesinde RGB damgası gerçek yakalama zamanı değil → RGB eşzamanlılığı bu dosyayla test edilemez.
Hareket sinyalleri (dizinin tek ortak hareketi: tekne/kamera dönmesi; hedef yok): IMU |ω| (referans), IR/RGB/olay görüntüsünde ardışık kareler arası faz korelasyonu kayması, olay aktivitesi (ort. |piksel − ortanca|).
Sonuçlar (`sensync.align.time.estimate_pair`, dt=5 ms, 0,1 s ortalama; eşikler MMAUD'dan, burada ayarlanmadı):
- IMU → olay aktivitesi: **+16 ms**, peak_r 0,96, sigma 3,9 ms, block_std 8,3 ms (kapı: ok).
  **Bilinen ofsetle sınama (gerçek sinyalde enjekte):** +0,37 / −1,2 / +2,5 / −6,0 s enjekte → tahmin hata ±3 ms (sabit +16 ms yerel ofset hariç), hepsi kapıyı geçti.
  Veri eşzamanlı olduğu iddia edildiği için +16 ms gerçek ofset olarak doğrulanamaz (olay karesi biriktirme penceresi 10 ms; yarı pencere gecikmesi ~5 ms ile uyumlu bir mertebede).
- IMU → IR (kayma büyüklüğü): +18 ms ama peak_r 0,55, block_std 77 ms → kapı `weak` (doğru ret). İşaretli bileşen: gyro_z → IR dx **+47 ms**, peak_r 0,79, block_std 58 ms (kapıdan geçmez).
  UYARI: gyro_y → IR dy −761 ms, peak_r 0,63, sigma 2,3 ms, block_std 34 ms: kapı bunu **kabul eder** ama diğer kanallarla çelişir (muhtemelen sahte). Kapı tek başına bu durumu yakalamıyor; çok kanallı tutarlılık gerekir.
- RGB/olay "faz korelasyonu kayması" ile IMU: peak_r 0,15–0,28, lag 2,4 s / 24 s (anlamsız) → kapı hepsini reddeder. Sahne (su/gökyüzü, ham olay görüntüsü) faz korelasyonu için uygun değil.
- Sonuç: gerçek eşzamanlı veride ofset ~0–50 ms bulundu, enjekte edilen ofsetler geri kazanıldı, kapı kötü sinyalleri reddetti; kapının kabul ettiği bir sahte tepe de görüldü.

## Adım 3 — MM-AntiUAV (HF `yifwang/MM-AntiUAV`, CC BY 4.0 + kullanım kuralları: yalnız akademik araştırma/eğitim, gözetim ve silahlaştırma yasak) (2026-11-27)
Gerçek çok-hedefli termal video: 25 fps, 640×512, 750 kare, karede ortalama ~46 (en çok 77) drone sürüsü, kare başına kutu + hedef kimliği (MOT biçimi `kare,id,x,y,w,h,...`). 7 video indirildi (001–006, 010; ~27 MB).
Ne yapıldı: `bench/mmanti.py` (dedektör: beyaz top-hat + eşik + bileşenler; parametreler yalnız video 001 kareleri 100–140'ta seçildi, öteki videolar dışarıda), sensync `associate_tracks` ile nedensel ilişkilendirme.
Bulgular (sırayla):
1. **GT ↔ video zamanı:** GT kareleri video karelerine 0 kare kaymayla oturuyor (tepe 0: 001'de dedektör geri çağırma 0,81 vs ±1 kare 0,78; 002'de 0,93 vs 0,88); kutu merkezi ile dedektör arası ortanca fark <1 px.
2. **Kamera hareketi** ilişkilendirmeyi bozuyordu: GT hedeflerinin ortak kare-kare kayması ortanca 1,2 px, p95 19 px; ortak hareket çıkarılınca kalan 0,35 px (p90 1,9). Sabit piksel düzleminde kimlik ilişkilendirme (001, GT kutuları): 949 kimlik değişimi, hedef başına 3,69 iz.
   Yeni `stabilize` aşaması (`sensync/track/stabilize.py`: kare çiftlerinde yer değiştirme oylaması, birikimli çıkarma): kaymayı GT hedef kimlikleriyle karşılaştırılan ortak harekete göre ortanca 0,00 px, p90 0,27, p99 1,41 hatayla buluyor (kare %99'u <2 px).
3. **Bulunan hata (`associate_tracks` birleştirme):** iz birleştirme kuralı "aynı yerde, aynı hızda" ölçütünü *belirsizliği büyümüş, hedefi kaçırmış (coasting) izlere* de uyguluyordu; yoğun sürüde komşu hedefleri tek izde topluyordu (001: 33 iz, saf değil: saflık 0,22).
   Düzeltme: yalnız son 0,2 s içinde güncellenmiş izler birleşebilir (`merge_max_coast_s`). Sentetik 2–3 hedef kıyaslaması değişmedi (kimlik değişimi 0–2, yeniden girişte aynı kimlik %96–100). Birim test: düzeltmesiz sürümde başarısız oluyor.
4. Sonuç tablosu (stabilize + birleştirme düzeltmesi; GT kutuları = yalnız ilişkilendirme, dedektör = gerçek uçtan uca; geri çağırma/kesinlik: GT merkezine 10 px içindeki satır payı):
   | video | kaynak | geri çağ. | kesinlik | iz/GT-kimliği | kimlik değişimi | saflık |
   |---|---|---|---|---|---|---|
   | 001 (ayar) | GT kutuları | 1,00 | 1,00 | 1,71 | 232 | 0,73 |
   | 001 (ayar) | dedektör | 0,82 | 0,78 | 2,25 | 335 | 0,84 |
   | 002 | GT / dedektör | 1,00 / 0,89 | 1,00 / 0,83 | 1,15 / 1,75 | 24 / 159 | 0,85 / 0,86 |
   | 003 | GT / dedektör | 1,00 / 0,72 | 1,00 / 0,79 | 1,18 / 4,66 | 18 / 442 | 0,76 / 0,74 |
   | 004 | GT / dedektör | 1,00 / 0,77 | 1,00 / 0,79 | 1,01 / 3,35 | 3 / 351 | 0,76 / 0,73 |
   | 005 | GT / dedektör | 1,00 / 0,83 | 1,00 / 0,94 | 1,03 / 2,58 | 8 / 259 | 0,83 / 0,66 |
   | 006 | GT / dedektör | 1,00 / 0,84 | 1,00 / 0,90 | 1,03 / 2,28 | 3 / 138 | 0,95 / 0,88 |
   | 010 | GT / dedektör | 1,00 / 0,89 | 1,00 / 0,56 | 2,00 / 2,40 | 5 / 12 | 1,00 / 0,93 |
   Okuma: ilişkilendirmenin kendisi 3–24 kimlik değişimiyle iyi (001 hariç: 232, ~46 hedef/kare). Uçtan uca darboğaz dedektör: kaçırmalar ve yanlış alarmlar 138–442 değişim ve hedef başına 2,3–4,7 iz üretiyor. "Saflık" iz başına en çok görülen GT kimliği payı;
   GT kimliği bir hedef çıkıp girince değişebildiği için tek başına hata değildir (iz sayısı < GT kimliği sayısı).
5. Eşleşmeyen dedektör satırlarının (GT'ye >10 px) %69–98'i (001'de %69, öteki videolarda %87–98) bir ize atanıyor: yanlış alarm/etiketsiz nesne süzülmüyor. Bunların ne kadarının gerçek ama etiketsiz drone olduğu ölçülmedi.
Sınırlar: kamera ötelemesi dışında hareket (zoom, dönme, paralaks) modellenmedi; intrinsics bilinmiyor (varsayım fx=fy=genişlik); dedektör eşikleri tek videoda seçildi; 7/300 video kullanıldı; tek hedef sınıfı (drone sürüsü), arka plan bulut.

## Adım 4 — Dedektör düzeltmesi ve bire-bir değerlendirme (MM-AntiUAV)
Değişiklik (Opus önerisi, parametreler yalnız video 001'de seçildi; 002–010 ayrılmış test): bileşen kabulü için top-hat tepe değeri ≥100, dilation kaldırıldı,
yanan "Channel 2" yazısı ve siyah kenar dolgusu maskelendi. Değerlendirme artık bire-bir (Hungarian, 10 px) ve IDF1 içeriyor (eski satır-bazlı precision şişikti).

| video | det P | det R | det F1 | IDF1 (GT kutu) | IDF1 (dedektör) | ID sw (GT kutu → dedektör) |
|---|---|---|---|---|---|---|
| 001 | 0.91 | 0.86 | 0.88 | 0.70 | 0.66 | 232 → 352 |
| 002 | 0.98 | 0.92 | 0.95 | 0.84 | 0.70 | 24 → 130 |
| 003 | 0.98 | 0.85 | 0.91 | 0.76 | 0.60 | 18 → 497 |
| 004 | 0.97 | 0.88 | 0.92 | 0.75 | 0.58 | 3 → 466 |
| 005 | 0.98 | 0.88 | 0.93 | 0.83 | 0.59 | 8 → 298 |
| 006 | 0.99 | 0.89 | 0.94 | 0.95 | 0.84 | 3 → 166 |
| 010 | 0.99 | 0.93 | 0.96 | 0.54 | 0.72 | 5 → 68 |

Okuma: tespit artık iyi (F1 0.88–0.96, ayrılmış videolarda da). Darboğaz izleyici: kusursuz GT kutularıyla bile IDF1 0.54–0.95; dedektörle ID değişimi 20–150 kat artıyor
(kaçan %8–15 tespit → izler kopuyor). Sıradaki iş: kopan izleri yeniden bağlama / yeniden tespit (Opus listesi, madde "re-detection").
Not: video 010'da dedektör GT kutudan daha yüksek IDF1 veriyor (GT kutu merkezleri bu videoda gürültülü/seyrek olabilir) — yorumlanmadı, açık.

## Adım 5 — Sıkı zaman kapısı (opt-in) ve kalibrasyon yöntemleri kıyası
Kod: `estimate_pair(strict=True)` / `TimeAlignStage(strict=True)`: (1) iki yönlü arama: en negatif korelasyon seçilen pozitif tepenin ≥%90'ı ise "anti-korele" ret; (2) serbest blok uzlaşması: 4 bloğun ≥3'ü ±3 s aramada global lag'a 50 ms içinde olmalı.
Boş-hipotez testleri (tests/test_time_strict.py): gerçek çift kabul + lag geri kazanımı; anti-korele, zaman-tersi, bağımsız (60 deneme ≥%97 ret), yarı-değişmiş (29/30 ret). Tüm paket 87 test geçti. Varsayılan davranış değişmedi.

Opus kıyası (/tmp/tocal; aynı sinyal, aynı kapı; henüz pakete girmedi):
- Mevcut kapının "0/144 yanlış kabul" sonucu iyimser: bench ofseti zorlamıyor. Akış başı rastgele kırpılınca 33 kabulün 4'ü yanlış (34–49 ms, sınırda).
- IR'de çok kanallı doğrusal eşleme (işaretli gyro xyz → IR dx,dy): enjekte ofsette 0/36 başarısızlık, pencereler arası IQR 1.7 ms (Pearson 38 ms). Tahmin +44 ms, FINDINGS'teki gyro_z→dx +47 ms ile uyumlu. Gerçek ofset yer gerçeğiyle doğrulanamaz.
- GCC-PHAT pencereleme olmadan 0 lag'a kilitleniyor (kamera sentetikte 6 yanlış kabul, OctoSense'te 26–36/36 başarısız): kullanma.
- Norm tabanlı kapı çok kanallı yöntemin doğru tahminlerini reddediyor; kapı yönteme göre seçilmeli.
- Yapılmayacaklar: Kalibr/eKalibr (tahta kaydı yok), DTW, MI tabanlı LiDAR-kamera.
Plan: TIME_ESTIMATORS kaydı + Gate nesnesi → baseline'lar → SO(3) kısıtlı linear_map → z=hata/σ kalibrasyonu + çevrim kapanışı → B-spline ortak ince ayar (td+R+drift, CRLB) → Umeyama/RANSAC + td'li Kalman.

## Adım 6 — Çok kanallı kestirici pakete alındı, σ kalibrasyonu, görsel sayfa
- `sensync/align/vector.py` (`linear_map_curve`, `estimate_pair_vec`), `TimeAlignStage(method="linear_map")`; `speed_signal` artık `_deriv_grid` üzerinden (tekrar yok). Testler: tests/test_vector_lag.py (rotasyon+ölçek altında lag, işaret çevrilmiş kanallar, ilişkisiz vektörler), stage testi. σ bu yöntemde yok (nan); kapı R², blok yayılımı ve sınır denetimine dayanır.
- OctoSense IR, 12 s'lik 6 pencere: çok kanallı 40–50 ms'de sabit; tek kanal Pearson pencere bazında dağılıyor (tam kayıtta +18 ms ama kapıdan geçmiyor).
- σ kalibrasyonu (bench/calib_z.py, sentetik, kapıdan geçenler): std(z) RGB 0,87 / IR 0,62 / radar 1,12 (n=16/16/12). Kameralarda σ temkinli, radarda hafif aşırı güvenli; örnek az.
- Görsel sayfa: artifact "sensync: gerçek veri testleri (güncel)".

## Adım 7 — Opus mimari/kod incelemesi (Opus raporu, düzeltmeler uygulandı)
Sonuç: mimari bu kapsam için uygun; ciddi aşırı mühendislik yok (registry 26 satır, aşamalar basit `run(rec)`). Önerilen "TIME_ESTIMATORS registry + Gate nesnesi" planı İPTAL (2 kestirici için gereksiz).
Çalıştırarak kanıtlanan hatalar ve düzeltmeler:
- H1 strict_checks blok araması 0 yerine global lag çevresinde: |lag|>3 s olan doğru çiftler (kayıt başları farklı) yanlışlıkla reddediliyordu (4 s, 8 s → ret; sentetik ve uçtan uca). Test eklendi (4 s, 8 s). Düzeltmeden sonra null testinde 2/60 yanlış kabul çıktı (zaman-tersi, −26 s, peak_r 0.39/0.48); kabul kuralı artık stage'in min_peak_r=0.5'ini de içeriyor (test bunu uyguluyor) → 60/60 ret.
- H2/H3 geçersiz `method` ve `linear_map+strict` artık açık ValueError (strict çok kanallıda yok sayılıyordu).
- H4 σ=inf artık weak (nan = yöntemde σ yok, atlanır).
- H5 `radar_detect` sonrası `common_timeline` 1-B kolonlarda çöküyordu: düzeltildi + test.
- H6 MOT metrikleri çevrimdışı: kısa izler sonradan siliniyor, ilk ölçümler onaylanınca geriye dönük kimlik alıyor. Docstring düzeltildi; mmanti IDF1/P sayıları ÇEVRİMDIŞI rakamlar (çevrimiçi rakam ölçülmedi).
- Temizlik: `run_pipeline`, `speed_signal(**kw)`, `estimate_lag_windows` (+test) silindi, `eval` → `json.loads`, `max_offset_s` ihlali artık "peak at edge" değil kendi mesajıyla weak.
Açık kalanlar (ölçüldü, yapılmadı): drift (60 s'de 1000 ppm → uçlarda ±30 ms hata, kapı hâlâ ok; sabit ofset modeli sınırı), stres senaryolarında drift/gecikmeli başlangıç yok, linear_map için σ yok (z-kalibrasyonu yapılamıyor), ortak `xcorr.py` ve `track/geom.py` yinelenen kod birleştirmesi (S2, S3).

## Adım 8 — Tur 1 (karar: planlayıcı Opus; kod: uygulayıcı; sonra ikinci Opus incelemesi)
### 8.1 Saat kayması (drift) kestirimi ve stres senaryoları
Kod: `ClockModel(drift, t_ref_ns)` + `align_ns` (hizalı = kayıtlı − ofset − drift·(kayıtlı − t_ref); drift yoksa eski tamsayı yolu), `schema.t_aligned_ns`, `spatial` etiket zamanı ve `export` bu yolu kullanıyor; manifest `clock_drift_ppm`/`clock_t_ref_ns` okuyup yazıyor. `align/time.py`: tek ortak `block_lags` (önceki üç kopyanın yerine), `fit_drift` (blok gecikmelerine doğru), `two_pass` (drift bulunursa korelasyon tepesini en yükselten kayma civarda taranır, SB kayma çıkarılıp yeniden kestirilir), `PairEstimate.drift_ppm/drift_se_ppm/drift_applied`, `TimeAlignStage(estimate_drift=True)`. `linear_map` aynı yolu kullanıyor.
Uygulama kuralı: |drift| > 3σ, uçlarda etkisi > 5 ms, |drift| ≤ 2000 ppm, doğru blok yayılımının ≥%40'ını açıklıyor, **örtüşme ≥ 45 s**. Son kural ölçümden: 30 s'lik kayıtlarda (unknown_intrinsics, tohum 13/15) model uyuşmazlığı ±1700 ppm'lik sahte kayma üretip 2 yanlış kabul yaptı; 45 s altında sabit ofset modeli korunuyor.
Stres (yeni `drift` = 60 s, rgb +1000, ir −1000, rad +300 ppm; `late_start`; ölçüt = kaydın uçlarındaki hata, `edge_err_ms`):
- drift, kamera, uç hata ortancası: **29,6 ms (kayma kapalı) → 7,4 ms**; 12/12 ok, yanlış kabul 0. Hedef ≤5 ms TUTMADI: kalan hata kayma kestirimi belirsizliğinden (se 75–250 ppm × 30 s). Radar (300 ppm) kayma gözlenemiyor, uygulanmıyor (uç hata 20 ms, bu radarın kendi ofset hatası).
- late_start: yanlış kabul 0 (önceki sürümde Opus'un ölçtüğü 4/33'ün yerine).
- Eski 8 senaryo, tohum 10–15: yanlış kabul **0** (kameralarda maneuver/big_offset/epoch 12/12 ok).
- Not: bloklar 4 yerine 8 yapılınca radar maneuver 6/6 weak ve kapsama düştü (gürültülü kısa bloklar); 8 blok yalnız ≥48 s kayıtta kullanılıyor.
Gerçek veri, OctoSense IMU→olay (54 s, tek kayıt): yerel kayma −269 ± 262 ppm → uygulanmadı (doğru). 500 ppm enjekte: tahminler +240 ve −764 ppm (se ≈260): bireysel olarak 3σ'ya ulaşmadığı için uygulanmadı, ama fark 509 ve 495 ppm: tahminci yansız, çözünürlük bu sinyalde ~800 ppm (3σ). Opus kabul ölçütü "±150 ppm" TUTMADI.
Testler: tests/test_drift.py (7), toplam 101 test geçti.

### 8.2 MOT: çevrimiçi IDF1, σ ve iz sürme süresi (ayar yalnız video 001'de)
Kod: `MotResult.assign_online` (atama anında iz onaylıysa kimliği, değilse −1; geriye dönük değişmez), bench/mmanti.py çevrimdışı ve çevrimiçi skorları yazıyor (`SCAN=1` → tek video üzerinde σ×coast taraması). Test: `test_assign_online_never_labels_before_confirmation_and_never_revises`.
Tarama (video 001, dedektör satırları, `default_sigma_px` ∈ {1,1.5,2,3,4} × `max_coast_s` ∈ {0.5,1,2,5,60}): en iyi σ=3, coast=1 s (IDF1 0,80; varsayılan σ=1, coast=60 → 0,66). Genel örüntü: coast ≥ 5 s hep kötü (ölü iz yeni kimliği yutuyor), σ ≥ 2 daha iyi.
Ayrılmış videolar (002–010, parametre bu videolarda SEÇİLMEDİ), dedektör, IDF1 eski varsayılan → σ=3/coast=1: 002 0,70→0,89; 003 0,60→0,68; 004 0,58→0,79; 005 0,59→0,73; 006 0,84→0,86; 010 0,72→0,92 (ortalama 0,67→0,81, hedef +0,10 sağlandı). Çevrimiçi IDF1 çevrimdışından en fazla 0,02 düşük (002 0,89/0,89; 004 0,79/0,79; 010 0,92/0,90).
**DÜZELTME (Adım 4):** "kusursuz GT kutularıyla bile IDF1 0,54–0,95" bulgusu parametre kaynaklıydı (coast 60 s, σ 1 px): aynı kutularla σ=3/coast=1 → 0,84–0,97 (001 0,93; 003 0,61 hâlâ düşük: GT'de yakın komşular). Darboğaz "yalnız dedektör" değil, izleyici ayarıydı.
Aşama varsayılanları DEĞİŞMEDİ (sentetik devir senaryosu için 60 s gerekli); bench ve README bu iki değeri açıkça veriyor. `bench/multi_target.py 4`: değişmedi (kimlik değişimi 2/12 hedef, yeniden girişte aynı kimlik %97–100).
Belirsizlik: IDF1, GT'de bir drone çıkıp girince yeni kimlik alıp almadığına bağlı; bu veri setinde belgelenmedi.

### 8.3 Kopan izleri yeniden bağlama: YAPILMADI (planın koşulu tutmadı)
Plan: ID değişimlerinin ≥%30'u "ara > 5 kare + yeni doğmuş iz" ise yaz. Ölçüm (σ=3, coast=1, dedektör): 003: 21/239 (%9), 004: 16/181 (%9), 005: 17/126 (%13). Değişimlerin ~%50'si ≤5 kare (62+51+38 kare-boşluğu ≤1): izler kopmuyor, komşu hedefler arasında atama değişiyor. Yeniden bağlama bunu çözmez; neden: yakın komşular + dedektör gürültüsü (ilişkilendirme belirsizliği). Kod yazılmadı.

### 8.4 linear_map için σ ve z-kalibrasyonu
Kod: `align/vector.py::fisher_sigma_vec` (kanal başına artık varyansı v_j, kayma gradyanı (M·dA/dt)_j, kanallar toplanarak bilgi; artık zaman ölçeği tek-kanal koduyla aynı). `bench/calib_z.py` (n_seeds, method) genişletildi.
z = hata/σ, sentetik (maneuver, big_offset, epoch_mismatch × 14 tohum), yalnız kapıdan geçenler, kabul 0,7–1,4:
- pearson: rgb n=42 std(z) 0,81; ir n=42 0,72; radar n=33 0,81.
- linear_map: rgb n=42 0,97; ir n=42 0,88 (frac|z|<2 = 0,93); radar n=9 1,24 (n<30, yetersiz örnek).
Temiz sentetik vektör sinyalde std(z)=1,07 (30 çift).
Gerçek veri, OctoSense IR, 12 s'lik 5 pencere: pencereler arası lag yayılımı 3,2 ms, ortanca σ 1,2 ms → oran 2,7 (kabul 0,5–2'nin dışında): gerçek sinyalde σ ~2,7× fazla güvenli, alt sınır olarak oku. Kapı eşiği (`max_sigma`) için kullanılmıyor.

### 8.5 Çevrim kapanışı (`TimeAlignStage(closure=True)`)
r = offset_B + d_BC − offset_C, z = r/√(σ_B²+σ_BC²+σ_C²); |z|>3 ise σ'sı büyük olan akış weak. Rapor satırı `time_align_closure`.
Sentetik (3 senaryo × 8 tohum, 72 üçgen): |z|<3 oranı %100, std(z)=0,26 (σ'lar fazla temkinli ya da hatalar ilişkili), max |z| 0,69. Matematik testi: tutarlı saatlerde %95+ geçer, bir çifte 100 ms bozulma %99+ yakalanır (400 deneme, tests/test_time_align.py).
Gerçek veri, OctoSense gyro/olay/IR (Pearson, tek kayıt): gyro→olay +15,8 ms, gyro→IR +18,0 ms (r 0,55), olay→IR +18,5 ms; kapanış artığı +16,4 ms, z=0,71. IR'nin zayıf sinyali yüzünden z küçük; ama olay→IR çifti +18,5 ms çıktı, tutarlı olsaydı ~+2 ms beklenirdi: bu 16 ms'lik artık gerçek veride tek görülebilen tutarlılık işareti.
Test sayısı: 105.

### 8.6 İkinci Opus incelemesinin düzeltmeleri (uygulandı, yeniden ölçüldü)
- `align/xcorr.py` ayrıldı (time→xcorr←vector); ölü `_block_std`, parabola inceltme ve çift `min_n` hesabı silindi; `two_pass` yalnız 9 noktalı ızgarayı kullanır.
- 45 s kuralı artık blok merkezlerinin zaman aralığına bakar (geçerli örnek sayısına değil). `estimate_drift=False` drift'i ve ikinci geçişi gerçekten kapatır.
- Closure demotion artık `rec.report` satırını da günceller; manifestte ofsetsiz `clock_drift_ppm` hata verir; `align_ns` epoch ölçeğinde tamsayı kesinliği korur.
- Yeni testler: export→yükle tur-dönüş, linear_map drift, closure raporu, estimate_drift=False. Toplam 111 test geçti.
- Yeniden ölçüm (6 tohum): drift kameralar 12/12 ok, medyan uç hatası 6.5 ms (hedef ≤5 ms hâlâ tutmadı; kuyruk var), radar 4/6; late_start kameralar 12/12 ok (2.4 ms); eski 8 senaryo (tohum 10–15) **false_ok 0**.
- Açık: drift çözünürlüğü ~100–250 ppm; radar drift'te zayıf kalıyor.

## Görüntü düzlemi hizalama (align/image_map.py) — Anti-UAV RGB-T (2026-12-21)
- RGB 1920×1080 ↔ IR 640×512, 318 dizi, iki kipin bağımsız kutu etiketleri yer gerçeği olarak kullanıldı; her ölçüm ayrılmış veride.
- Düz yeniden boyutlandırma kullanılamaz: merkez hatası 45,9 px, aktarılan kutuların yalnız %0,9'u IoU≥0,5.
- Zoom kayıttan kayda değişiyor (ölçek 0,35–0,65). Kayıt içi sabit benzerlik dönüşümü 10,6 px; homografi/polinom yardımcı olmuyor (CV ile seçim çoğunlukla benzerlik).
- Hatanın asıl kaynağı zamanla değişen ofset: hızlı gimbal sıçramalarında ~1 karelik zaman farkı (20–60 px sivri hatalar) ve yavaş sürüklenme. Sabit zaman ofseti açıklamıyor (en iyi gecikme dizilere göre −15..+15 kare, tutarsız).
- Nedensel 5 karelik pencere ile ofset izleme (OffsetTracker): 10,2 → 2,1 px (etiketli yazışmalarla).
- Görüntü tabanlı kayıt (kenar haritası faz korelasyonu) başarısız: gökyüzü ağırlıklı çapraz kip karelerde hata 8,3 → 141 px. Bu yüzden etiketsiz yol hedef tabanlı: her kameranın kendi tespitleri.
- Etiketsiz öz-kalibrasyon (benzetimli tespitler: %20 kaçırma, 2 px gürültü, IR'de %15 sahte tespit): test 6,4 px statik, 4,0 px + nedensel izleme; IoU≥0,5 %62,5 (üst sınır %83,6). Gerçek dedektörlerle sonuç: experiments/antiuav_fusion.
- 18 birim testi (tests/test_image_map.py): bilinen dönüşümler, %30 aykırı değer, model seçimi aşırı uyum yapmıyor, hareketsiz hedefte reddetme / ön bilgiyle yalnız öteleme, nedensel izleyici geleceği kullanmıyor.
