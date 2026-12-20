# Anti-UAV RGB-T: görünür + termal kamera füzyonu ile dron tespiti

Veri: Anti-UAV RGB-T (318 eşli video, RGB 1920×1080 + IR 640×512, 20 fps; HF aynası `CornBac0n/Anti-UAV-RGBT`, lisans CC BY-NC 4.0).
Bölme: test = resmi test (10 kayıt, eğitimde hiç görülmeyen); doğrulama = eğitimden ayrılan 5 kayıt
(resmi val eğitimle aynı kayıtları paylaşıyor, bu yüzden kullanılmıyor).

## Hat
1. `prepare.py` — kare çıkarma; eğitim için etiketlerden RGB→IR hizalama (`sensync.align.image_map`).
2. `train.py` — ResNet-18 + CenterNet başlığı. Kipler: `ir`, `rgb` (kendi görüntüsünde), `rgbw` (IR ızgarasına
   çarpıtılmış RGB), `early` (4 kanal), `mid` (iki akış, kapılı özellik füzyonu). Füzyonda eğitim sırasında rastgele
   RGB kayması (±6 px) ve sensör düşürme (%15).
3. `infer.py` — testte **etiketsiz** hizalama: IR ve RGB dedektör çıktılarından sensync öz-kalibrasyonu + nedensel
   ofset izleme; geç füzyon; etiket tabanlı "oracle" hizalama ile karşılaştırma; 5/10/20 px kayma dayanıklılığı.
4. `run_all.sh WORK RESULTS` — hepsi (Kaggle'da `kaggle_notebook.ipynb`).

## Hizalama doğrulaması (`sensync/bench/antiuav_geom.py`, tüm sonuçlar ayrılmış veride)
| Yöntem | Merkez hatası (IR px), test | Aktarılan kutu IoU≥0,5, test |
|---|---|---|
| Düz yeniden boyutlandırma | 45,9 | %0,9 |
| Kayıt başına sabit kalibrasyon (etiket) | 10,6 | %41,5 |
| Etiketsiz öz-kalibrasyon (dizi başına, benzetimli tespitler) | 6,4 | %57,5 |
| + nedensel ofset izleme | 4,0 | %62,5 |
| Üst sınır (merkez kusursuz; iki etiket seti kutuyu farklı çiziyor) | 0 | %83,6 |
