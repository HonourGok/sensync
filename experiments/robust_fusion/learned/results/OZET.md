# Öğrenen füzyon: sonuç özeti (2026-12-26)

Ana sonuç: önceden bakılmamış 81 dizi, 4227 kare, 12 yapay bozulmanın ortalaması. Tolerans 10 piksel. Kurallar `PROTOCOL.md` içinde testten önce yazıldı.

| yöntem | termalde doğru yer | herhangi bir kamerada doğru yer | yanlış kutu |
|---|---|---|---|
| düz füzyon (`mid_aux`) | 0,782 | 0,824 | 0,123 |
| en yüksek skor kuralı | 0,712 | 0,850 | 0,104 |
| kural + sağlık denetimi (eski demo) | 0,747 | 0,898 | 0,045 |
| aynı veri, ek modül yok (`augment`) | 0,797 | 0,850 | 0,093 |
| **öğrenen model (`full`)** | **0,799** | **0,874** | **0,048** |
| *keşif: öğrenen model + sağlık denetimi* | *0,836* | *0,903* | *0,039* |

## Önceden yazılan koşullar
| koşul | fark [%95 GA] | sonuç |
|---|---|---|
| H1 sağlam durumda düz füzyondan geri kalmaz | -0,001 [-0,009, +0,007] | tuttu |
| H2 `located`, kuraldan iyi | +0,024 [+0,012, +0,034] | tuttu |
| H2b yanlış kutu kuraldan çok değil | 0,055 daha az [0,039, 0,074] | tuttu |
| H3 `ir_frame`, kuraldan iyi | +0,087 [+0,061, +0,111] | tuttu |
| H4 ek modüller, yalnız veriden iyi | +0,002 [-0,001, +0,004] | **tutmadı** |

## Zayıf yanlar
- H4 tutmadı: termal görüntüde yer bulma kazancı ek modüllerden değil, bozulmuş verilerle eğitimden geliyor.
- `located` kazancı tek bir durumdan, termal donmadan geliyor. O durum çıkarılınca öğrenen model kuralın biraz gerisinde: -0,012 [-0,025, -0,000].
  Eğitimde görülmeyen dört bozulmada da geride: -0,013 [-0,022, -0,005]. `ir_frame` kazancı ise bu iki alt kümede de sürüyor (+0,096 ve +0,084).
- Görünür kamera donduğunda öğrenen modelin yanlış kutu oranı 0,288. Sağlık denetimi eklenince 0,057'ye iniyor.
- Elle yazılmış sağlık denetimi, `located` ölçütünde tek başına öğrenen modelden iyi (0,898'e karşı 0,874).
- Bozulmalar yapay; veri tek veri setinden, test 10 kayıttan. Modeller yaklaşık 1,5-2 tur eğitildi.

## Keşif (planda yoktu)
Donan ya da kararan sensör sağlık denetimiyle bulunup diğer kameraya geçiliyor, kalan durumlarda öğrenen model kullanılıyor. Eşikler yalnız doğrulama verisinden.
Kurala göre: `ir_frame` +0,124 [+0,106, +0,141], `located` +0,053 [+0,046, +0,058], yanlış kutu -0,064 [-0,073, -0,057].
Bu birleşim test sonuçları görüldükten sonra denendi; kesin kanıt için yeni veride (ikinci veri seti) sınanmalı.

Yeniden üretim: `python report.py DETS OUT_DIR`, `python explore.py DETS`.
