# Sonuçlar — Kaggle Version 1 (2026-12-21, T4 ×2, 4 sa 8 dk)

Veri: train 18.734 kare (her 10. kare), val 4.889 (5 ayrık kayıt), test 28.511 (resmi test, 10 görülmemiş kayıt, her 3. kare).
Eğitim hizalaması: kayıt başına CV seçimi → 29 benzerlik, 5 afin, 3 homografi.

## Eğitim (val AP50, en iyi epoch)
| Model | epoch | val AP50 |
|---|---|---|
| IR | 7 | 0.992 |
| RGB (kendi görüntüsü) | 6 | 0.748 (val'de 9/26 dizi gece) |
| RGBw (IR ızgarasında RGB) | 5 | 0.622 |
| Erken füzyon | 4 | 0.988 |
| Orta füzyon | 6 | 0.993 |

## Test — etiketsiz hizalama (gerçek dedektörlerle öz-kalibrasyon)
90/91 dizi kalibre edildi (1 reddedildi → kayıt düzeyi yedek). Merkez hatası: statik 6,6 px, + nedensel ofset izleme 5,3 px; aktarılan kutu IoU≥0,5: %55,8 → %58,9.

## Test — tespit (IR etiketlerine göre, IR ızgarası)
| Model | AP50 | AP25 | top-1 recall | boş karede yanlış alarm | gündüz AP50 | gece AP50 | TC AP50 |
|---|---|---|---|---|---|---|---|
| Yalnız IR | 0.896 | 0.917 | 0.878 | 0.129 | 0.878 | 0.971 | 0.854 |
| Yalnız RGB, IR'ye taşınmış | 0.380 | 0.567 | 0.549 | 0.307 | 0.331 | 0.667 | 0.325 |
| RGBw (etiketsiz hiz.) | 0.423 | 0.615 | 0.530 | 0.054 | 0.360 | 0.621 | 0.314 |
| Geç füzyon | 0.853 | 0.921 | 0.837 | 0.366 | 0.825 | 0.968 | 0.813 |
| Erken füzyon (etiketsiz hiz.) | 0.898 | 0.924 | 0.876 | **0.099** | 0.883 | 0.957 | 0.858 |
| Erken füzyon (oracle hiz.) | 0.906 | 0.931 | 0.884 | 0.094 | 0.893 | 0.957 | 0.869 |
| **Orta füzyon (etiketsiz hiz.)** | **0.906** | **0.935** | **0.890** | 0.124 | **0.892** | 0.964 | **0.869** |
| Orta füzyon (oracle hiz.) | 0.912 | 0.940 | 0.893 | 0.126 | 0.899 | 0.966 | 0.877 |

Ayrı ölçek: yalnız RGB kendi görüntüsünde ve kendi etiketleriyle AP50 0.935 (farklı etiket seti/çözünürlük; IR ızgarasındaki modellerle doğrudan kıyaslanamaz). Testteki LI alt kümesi gece alt kümesiyle aynı diziler.

## Dayanıklılık (her 3. test karesi, RGB'ye ek rastgele kayma)
| Kayma | 0 | 5 px | 10 px | 20 px |
|---|---|---|---|---|
| Erken füzyon AP50 | 0.895 | 0.892 | 0.882 | 0.872 (−2,3) |
| Orta füzyon AP50 | 0.904 | 0.902 | 0.899 | 0.895 (−0,9) |

## Yorum
- En iyi: orta füzyon, IR'ye göre +1,0 AP50, +1,2 top-1 recall; gündüz +1,4, TC +1,5. Gece IR zaten çok iyi (0,971), füzyon kazandırmıyor.
- Erken füzyon yanlış alarmı %12,9 → %9,9'a indiriyor (−%23), AP'de kazanç küçük.
- Etiketsiz hizalamanın bedeli küçük: oracle'a göre −0,6 (orta) / −0,8 (erken) AP50.
- Orta füzyon hizalama hatasına daha dayanıklı (20 px kaymada −0,9; erken −2,3). Eğitimdeki ±6 px kayma artırması ve kapılı füzyonun etkisi.
- Geç füzyon zararlı (yanlış alarm %36,6): RGB tespitleri IR ızgarasına taşınınca konum hatası ve iki etiket setinin kutu çizim farkı yüzünden eşleşmiyor.
- RGB'nin IR etiketleriyle zayıf skoru (0,38–0,49) dedektör hatası değil; iki etiket setinin kutu konvansiyon farkı + ~1 karelik zaman sapması. Bu da füzyonda RGB katkısını sınırlıyor; sınırlamayı gidermek için sonraki adım: RGB kendi etiketiyle yardımcı kayıp ya da zaman hizalı etiket aktarımı.
