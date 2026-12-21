# Sonuçlar — 2. tur (Kaggle notebooka5b1f292c8 V1, 2026-12-21, T4 ×2, 5 sa 54 dk)

Yenilikler: (a) RGB'nin kendi etiketi yardımcı hedef — RGB kutusu görüntüyle aynı dönüşümden geçirilir, böylece RGB
görüntüsüyle birebir örtüşür; RGB akışına ayrı bir tespit başlığı (yalnız eğitimde, ağırlık 0,5). (b) Komşu kare: her
akışa t ve t−1 (nedensel). Test: 1. turdaki etiketsiz hizalama (align_selfcal.json), aynı 28.511 test karesi.

## Eğitim
| Model | epoch (zaman bütçesi) | en iyi val AP50 |
|---|---|---|
| ir_t (IR + t−1) | 3 | 0.987 |
| mid_aux | 6 | 0.994 |
| mid_t | 3 | 0.990 |
| mid_aux_t | 3 | 0.990 |
Komşu kare veri okumayı ikiye katladı → aynı sürede yarı epoch (1. turda IR 7, orta füzyon 6 epoch).

## Test (IR etiketleri, etiketsiz hizalama; parantez: oracle hizalama)
| Model | AP50 | AP25 | top-1 recall | yanlış alarm | gündüz | gece | TC |
|---|---|---|---|---|---|---|---|
| 1. tur IR | 0.896 | 0.917 | 0.878 | 0.129 | 0.878 | 0.971 | 0.854 |
| 1. tur orta füzyon | 0.906 (0.912) | 0.935 | 0.890 | 0.124 | 0.892 | 0.964 | 0.869 |
| ir_t | 0.889 | 0.909 | 0.851 | **0.099** | 0.872 | 0.961 | 0.844 |
| **mid_aux** | **0.909 (0.918)** | **0.941** | **0.895** | 0.134 | **0.895** | 0.967 | **0.874** |
| mid_t | 0.904 (0.912) | 0.936 | 0.879 | 0.111 | 0.888 | 0.969 | 0.866 |
| mid_aux_t | 0.905 (0.918) | 0.936 | 0.886 | 0.111 | 0.890 | 0.968 | 0.871 |

## Dayanıklılık (her 3. kare, ek RGB kayması)
| Kayma | 0 | 5 | 10 | 20 px | düşüş |
|---|---|---|---|---|---|
| 1. tur orta füzyon | 0.904 | 0.902 | 0.899 | 0.895 | −0,9 |
| mid_aux | 0.907 | 0.907 | 0.902 | 0.894 | −1,3 |
| mid_aux_t | 0.903 | 0.900 | 0.891 | 0.885 | −1,8 |

## Kapı ağırlıkları (RGB payı; ölçek stride 4 / 8 / 16 / 32)
| Model | tümü | gündüz | gece |
|---|---|---|---|
| mid_aux | 0.01 / 0.04 / **0.82** / 0.14 | 0.01 / 0.04 / 0.82 / 0.14 | 0.01 / 0.03 / 0.84 / 0.14 |
| mid_t | 0.01 / 0.54 / 0.49 / 0.20 | aynı | aynı |
| mid_aux_t | 0.00 / 0.21 / 0.24 / 0.32 | 0.00 / 0.23 / 0.25 / 0.30 | 0.00 / 0.16 / 0.19 / 0.42 |

## Yorum
- En iyi model mid_aux: IR'ye göre +1,3 AP50 (etiketsiz hizalama), +2,2 (oracle); 1. tur orta füzyona göre +0,3 / +0,6. Tek
  koşu; farkın bir kısmı tohum gürültüsü olabilir.
- Yardımcı hedef RGB'yi gerçekten devreye soktu: stride-16 özelliklerinde ağırlığın %82'si RGB'den; ince konum (stride 4–8)
  IR'den. RGB "ne" sorusuna, IR "tam nerede" sorusuna katkı veriyor.
- Hizalama artık daha önemli: mid_aux'ta etiketsiz → oracle farkı 0,9 puan (1. turda 0,6). Daha iyi hizalama doğrudan kazanç.
- Komşu kare AP'yi artırmadı (yarı epoch ile eğitildi, kıyas tam adil değil) ama yanlış alarmı düşürdü: IR %12,9 → %9,9,
  orta füzyon %12,4 → %11,1. Kayma dayanıklılığı biraz azaldı.
- Kapılar gece/gündüze pek uyum sağlamıyor; testteki "gece" dizileri alacakaranlık (RGB hâlâ iyi görüyor).
