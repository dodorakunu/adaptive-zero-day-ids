# False Positive (Yanlış Alarm) Düşürme Çalışması ve 2. Yöntem (`4c`: Protokol + SPOT + Gizli Uzay Mahalanobis)

**Tarih:** 2026-12-27  
**Rol:** Ana sistemin (`Tam — Adaptif Median`) yanında bağımsız **2. Yöntem (Yüksek Kesinlik / Düşük FPR)** olarak kaydedilmiştir.  
**Kod Modülü:** [fpr_reduction.py](../../../src/threshold/fpr_reduction.py)  
**Konfigürasyon:** [fpr_reduction_combo_v2.json](../../configs/fpr_reduction_combo_v2.json)  
**Test Koşucusu:** [evaluate_fpr_reduction_methods.py](../../runners/evaluate_fpr_reduction_methods.py)  
**Literatür Taraması:** [literature_review_fpr_reduction.md](literature_review_fpr_reduction.md)  
**Ham Metrikler:** [metrics.json](metrics.json)  

---

## 1. Veri Politikası (SDD 9.1)

Tüm kalibrasyonlar yalnızca **Pazartesi normal** kesitlerinden (`normal_training`, `normal_calibration`), tüm değerlendirmeler ise kilitli olmayan **Pazartesi** (`previous_distribution_test`, `105.734 BENIGN`) ve **Salı** (`reference_validation`, `445.892` kayıt = `432.057 BENIGN` + `13.835 Saldırı`: `7.938 FTP-PATATOR`, `5.897 SSH-PATATOR`) kesitlerinde yapılmıştır. `adaptation_stream` ve `final_test` **mühürlü** kalmıştır.

---

## 2. Kök Neden Bulgusu: Protokollere Göre Normal Skor Farkı

Pazartesi kalibrasyon setinde (`84.216` normal akış) protokol gruplarının MSE dağılımları birbirinden mertebe farkıyla ayrılmaktadır:

| Protokol Grubu | Kalibrasyon Kayıt | Medyan MSE | `Q88` | `Q97.5` | `Q99.9` | Salı Normal / Saldırı |
|---|---:|---:|---:|---:|---:|---|
| **Tümü (Global)** | `84.216` | `0.00020` | `0.00268` | `0.00853` | `0.03442` | `432.057` / `13.835` |
| **`TCP` (6)** | `40.409` | `0.00083` | `0.00426` | `0.01016` | `0.04217` | `231.929` / `13.835` |
| **`UDP` (17)** | `43.796` | `0.00011` | `0.00069` | `0.00431` | `0.01760` | `199.812` / `0` |
| **`OTHER` (diğer)** | `11` | `0.10209` | `0.11036` | `0.17898` | `0.20046` | `316` / `0` |

- `OTHER` protokolündeki **316 normal Salı akışının medyan MSE'si `0.170`** olduğu için tamamı global Kırmızı eşiğin (`0.0344`) üstünde kalıp tek başına **316 Kırmızı yanlış alarm** üretiyordu.
- `TCP` normal trafiğinin medyan MSE'si `UDP`'nin **7,5 katı** olduğundan global eşikler `UDP` tarafından aşağı çekiliyor ve `TCP`'de gereksiz yanlış alarmlar doğuyordu.

---

## 3. Tüm Tekniklerin Karşılaştırma Tablosu

| Yöntem | Pzt FP (`105K`) | Pzt FPR | Salı FP (`432K`) | Salı FPR | Salı TP (`13.835`) | Recall | `FTP` | `SSH` | Precision | **F1** | **ROC-AUC** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0. Ana Sistem (`Tam Adaptif`)** *(referans)* | `436` | `%0,41` | `3.641` | `%0,84` | `13.709` | `%99,09` | `7.929` | `5.780` | `%79,01` | `0.8792` | `0.9618` |
| **0b. Statik Global MSE** | `260` | `%0,25` | `3.494` | `%0,81` | `13.699` | `%99,02` | `7.929` | `5.770` | `%79,68` | `0.8830` | `0.9650` |
| **1a. Per-Proto (Naif — Tabansız)** | `1.177` | `%1,11` | `4.014` | `%0,93` | `10.285` | `%74,34` | `4.769` | `5.516` | `%71,93` | `0.7311` | `0.9650` |
| **1b. Per-Proto (Taban Korumalı)** | `213` | `%0,20` | `2.158` | `%0,50` | `13.445` | `%97,18` | `7.927` | `5.518` | `%86,17` | `0.9134` | `0.9650` |
| **2a. SPOT (EVT $q=10^{-4}$)** | `232` | `%0,22` | `3.037` | `%0,70` | `13.697` | `%99,00` | `7.927` | `5.770` | `%81,85` | `0.8961` | `0.9650` |
| **2b. DSPOT (Akış EVT $q=10^{-4}$)** | `229` | `%0,22` | `3.031` | `%0,70` | `13.697` | `%99,00` | `7.927` | `5.770` | `%81,88` | `0.8963` | `0.9650` |
| **3a. Gizli Uzay Mahal + MSE ($w=0.25$)** | `263` | `%0,25` | `3.664` | `%0,85` | `13.710` | `%99,10` | `7.927` | `5.783` | `%78,91` | `0.8786` | `0.9668` |
| **3b. DAGMM-GMM Enerji ($K=8$)** | `1.372` | `%1,30` | `4.969` | `%1,15` | **`13.721`** | **`%99,18`** | `7.931` | **`5.790`** | `%73,41` | `0.8437` | **`0.9680`** |
| **4a. Kombo: Per-Proto + SPOT** | `200` | `%0,19` | **`1.907`** | **`%0,44`** | `13.421` | `%97,01` | `7.927` | `5.494` | **`%87,56`** | `0.9204` | `0.9650` |
| **4b. Kombo: Per-Proto + DSPOT** | **`193`** | **`%0,18`** | `2.020` | `%0,47` | `13.421` | `%97,01` | `7.927` | `5.494` | `%86,92` | `0.9169` | `0.9650` |
| **4c. 2. Yöntem: Üçlü Kombo (Proto+SPOT+Mahal)** | **`202`** | **`%0,19`** | **`1.992`** | **`%0,46`** | **`13.500`** | **`%97,58`** | **`7.927`** | **`5.573`** | **`%87,14`** | **`0.9207`** | **`0.9668`** |

---

## 4. Önceki En İyiler ile Doğrudan Karşılaştırma

| Sistem | Pzt FPR *(FP)* | Salı FPR *(FP)* | **F1** | **Recall** *(TP)* | **ROC-AUC** |
|---|---:|---:|---:|---:|---:|
| **Önceki Ana Sistem** (`Tam — Adaptif Median`) | `%0,41` (`436`) | `%0,84` (`3.641`) | `0.8792` | **`%99,09`** (`13.709`) | `0.9618` |
| **Önceki En İyi F1 (M05+M06)** (`Dengeli — Adaptif Median`) | `%0,31` (`329`) | `%0,62` (`2.693`) | `0.9056` | `%98,86` (`13.677`) | `0.9618` |
| **Önceki En İyi F1 (Sabit Model)** (`Dengeli — Sadece Eşik`) | `%0,23` (`242`) | `%0,60` (`2.599`) | `0.9057` | `%98,32` (`13.602`) | `0.9650` |
| **2. Yöntem (`4c`: Proto + SPOT + Mahal)** | **`%0,19`** (`202`) | **`%0,46`** (`1.992`) | **`0.9207`** | `%97,58` (`13.500`) | **`0.9668`** |
| **Değişim *(vs. Önceki Ana Sistem)*** | **`-%53,7`** (`-234`) | **`-%45,3`** (`-1.649`) | **`+0.0415`** | `-1,51 puan` (`-209`) | **`+0.0050`** |

---

## 5. Karşılaştırma Grafikleri

### A) Tüm FP Düşürme Teknikleri: FPR, Pareto ve Katman Kırılımı
![FP Düşürme Teknikleri Karşılaştırması](figures/fpr_reduction_techniques_comparison.png)

### B) Yakalanan Saldırılar (FTP / SSH ve Alarm Rengi Dağılımı)
![Yakalanan Saldırılar Karşılaştırması](figures/fpr_techniques_detected_attacks.png)

### C) Önceki En İyiler vs. 2. Yöntem (`4c` Üçlü Kombo)
![Önceki En İyiler vs Yeni En İyi](figures/previous_best_vs_new_best.png)

---

## 6. Önemli Teknik Notlar

1. **Taban Koruması (`floor_with_global=True`) Şarttır:** Naif protokol bazlı eşikleme (`1a`), `UDP` eşiğini global gürültü tabanının 4 kat altına çektiği için Pazartesi yanlış alarmlarını `1.177`'ye patlatır. `max(global, proto)` kuralı (`1b`, `4a`, `4c`) bu sorunu tamamen çözer.
2. **Kırmızı Katman vs. Turuncu Katman Dengesi:** `SPOT (q = 1e-4)` Kırmızı yanlış alarmları `1.070 → 39`'a (**-%96,4**) indirir; çoklu akış saldırılarını Turuncu katman devralır (`9.981 TP`). Tek-akış zero-day hassasiyetini daha yüksek tutmak istenen senaryolarda `1b` (`Kırmızı TP = 671`, `F1 = 0.9134`) veya `SPOT q = 5e-4` seçilebilir.
3. **Tekrar Çalıştırma:**
   ```bash
   python -m experiments.runners.evaluate_fpr_reduction_methods
   ```
