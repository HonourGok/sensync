# Literatür haritası (2026-11-27; hedefli tarama, kapsamlı DEĞİL — 3+9 web araması; her kalem için yalnız özet sayfası okundu)

Durum: bu dosya "ne var, projeye nasıl bağlanır" haritasıdır. Her başlıkta yöntemin hangi tarafını okuduğum yazılıdır; tam metin okunmadan
yöntem ayrıntısı veya sayı alıntılanmamıştır. Opus'un entegrasyon tasarımı geldiğinde "Projeye bağlantı" sütunu güncellenecek.

## A. Zamansal kalibrasyon (hareket sinyali tabanlı)
- Açısal hız normu çapraz korelasyonu: eKalibr-Inertial (arXiv 2509.05923; eşitlik ‖ω_c‖≡‖ω_b‖), MVSEC (arXiv 1801.10202; iki IMU jiroskop büyüklüğü). Projedeki `time_align` bunun hedef-düzeyi LOS hızı sürümü.
- Çevrimiçi zamansal kalibrasyon ve gözlenebilirlik: Li & Mourikis, IJRR 2014 (kamera-IMU, MSCKF). Özyinelemeli süzgeçle zamansal kalibrasyon ve tutarsızlık: "A Question of Time" (arXiv 2106.00391; NIS/NEES ile).
- Olay kamerası: motion-based temporal+rotational calibration (arXiv 2508.12564), olay yoğunluğu hizalaması ile donanımsız senkron (arXiv 2507.04314).

## B. Sürekli-zaman (B-spline) uzay-zaman kalibrasyonu
- Kalibr (Furgale ve ark.; çok kamera + IMU, sürekli zaman B-spline). iKalibr (arXiv 2407.11420, hedefsiz), iKalibr-RGBD (2409.07116), eKalibr-Stereo (2504.04451), eKalibr-Inertial (2509.05923), M-LIC çok LiDAR/kamera/IMU hedefsiz (2501.02821), rolling-shutter sürekli zaman (2108.07200).
- Projeye bağlantı: girdi türü (piksel/görüntü, IMU ham verisi) bizim hedef-düzeyi iz akışından farklı; doğrudan değil, IMU↔kamera kısmı baseline olarak düşünülebilir (Opus tasarımı bekleniyor).

## C. Hedef/yörünge düzeyinde radar–kamera ve izleme tabanlı kayıt (bizim kurulumumuza EN YAKIN)
- Targetless radar–camera calibration via trajectory alignment (PMC12737237): hareketli nesnenin gözlenen yörüngelerini hizalayıp radar-kamera sert dönüşümünü buluyor.
- Spatiotemporal calibration of 3D mm-wave radar-camera pairs (Wise, Cheng, Kelly; arXiv 2211.01871): hedefsiz, zaman ofseti + dönüşüm.
- Joint spatio-temporal bias estimation and tracking for GNSS-denied sensor networks (Edinburgh UDRC): izleme ile birlikte göreli zaman gecikmesi ve açı yanlılığı kestirimi.
- Sensör kaydı (registration/bias estimation) ve asenkron çok sensörlü yanlılık: McDonald/Kirubarajan ailesi (arXiv 1603.03449, 1603.03450), Pu ve ark. (arXiv 1710.02808, 2109.01823; ağırlıklı doğrusal olmayan EKK), Taghavi tezi 2016.
- DÜRÜSTLÜK NOTU: sensync'in "hedef izi düzeyinde zaman/uzay hizalama" fikri bu ailelerle örtüşüyor; yenilik iddiası ancak bunlarla doğrudan kıyaslama yapılırsa savunulabilir.

## D. Kamera–LiDAR(–IMU) hedefsiz uzay-zaman kalibrasyonu
- Spatiotemporal camera-LiDAR targetless & structureless (arXiv 2001.06175). Automatic targetless LiDAR–camera calibration: a survey (Artif. Intell. Rev.). Camera, LiDAR, IMU spatiotemporal calibration review (Sensors 2025, 25(17):5409; değerlendirme ölçütleri ve açık kaynak yöntem/veri listeleri içerir). Deep-learning LiDAR–camera calibration review (Sensors 2024).

## E. Değerlendirme ölçütleri
- MOT: HOTA (IJCV 2021; DetA, AssA, LocA), IDF1, MOTA, IDSW. Tutarlılık: NEES/NIS, ANEES, credibility aralıkları (Bar-Shalom); matris-değerli ölçüler (arXiv 2406.00861); NEES'in iyimser/kötümser asimetrisi (arXiv 2408.12360 içinde aktarılan eleştiri).

## F. Alan (hava hedefi) bağlamı
- Anti-UAV surveys (arXiv 2504.11967; MDPI Drones 8/9/518), olay kamerası drone tespiti incelemesi (arXiv 2508.04564), MMAUD tabanlı etiketsiz yörünge (arXiv 2507.03365; LiDAR yörüngesi ile kamerayı hareket tutarlılığıyla hizalıyor).
