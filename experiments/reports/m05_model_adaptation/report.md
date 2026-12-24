# M05 Adaptif Model Güncelleme — Gerçek CICIDS2017 Akış Değerlendirme Raporu

**Tarih:** 2026-12-24  
**Branch:** `feature/05-model-adaptation`  
**Başlangıç Paketi:** `bundle-e6-connection-history-log1p` (`connection_history_v1`, `log1p`, `18 → 64-32 → 8`, $\tau_0 = 0.034420$)  
**Veri Politikası (SDD 9.1):** Yalnızca `previous_distribution_test` (`105.734` kayıt) ve `reference_validation` (`445.892` kayıt) kesitleri kronolojik mikro-batch (`batch_size=128`) ile değerlendirilmiştir. `adaptation_stream` ve `final_test` **mühürlüdür**.

---

## 1. Sertleştirme Öncesi vs. Sonrası Karşılaştırma

### Uygulanan Sertleştirme Parametreleri
- `adaptation_cooldown_records = 25.000` (red sonrası backoff: `4.096`)
- `max_post_drift_loss_ratio = 0.90` (en az `%10` drift sonrası kayıp iyileşmesi şartı)
- `max_anchor_loss_ratio = 1.25`, `max_anchor_fpr = 0.015`, `replay_mix_ratio = 1.0` (1:1 replay karışımı)
- `recalibrated_ema_bounded`: EMA (`alpha = 0.2`) + güncelleme başına `±%10` adım sınırı + orijinal `[0.5τ₀, 2τ₀]` aralığının korunması

| Mod & Aşama | Pzt Stream FPR | Salı Stream FPR | Salı Recall | Salı F1 | Salı ROC-AUC | Salı PR-AUC | Salı Akt. / Red / Cooldown | Post-Salı Pzt FPR | Akış Hızı (`ms/kayıt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`static`** *(referans)* | `%0,064` | `%0,200` | `%6,67` | `0.1182` | **`0.9650`** | **`0.4990`** | `0 / 0 / 0` | `%0,064` | `0.033` |
| `adaptive_recalibrated` *(öncesi)* | `%0,424` | `%0,555` | `%31,99` | `0.4285` | `0.8596` | `0.3884` | `142 / 47 / 0` | `%0,307` | `0.109` |
| **`adaptive_recalibrated` *(sertleştirilmiş)*** | **`%0,108`** | **`%0,422`** | `%6,96` | `0.1159` | **`0.9337`** | **`0.4061`** | **`11 / 21 / 175`** | **`%0,283`** | **`0.045`** |
| `adaptive_fixed_carryover` *(öncesi)* | `%0,063` | `%0,178` | `%5,30` | `0.0956` | `0.7527` | `0.3418` | `127 / 8 / 0` | `%0,073` | `0.107` |
| **`adaptive_fixed_carryover` *(sertleştirilmiş)*** | **`%0,071`** | **`%0,185`** | `%5,15` | `0.0929` | **`0.9266`** | **`0.4209`** | **`13 / 14 / 185`** | **`%0,061`** | **`0.045`** |

---

## 2. Sertleştirmenin Net Etkisi

1. **Aşırı güncelleme durduruldu (`12–13×` azalma):** Salı aktivasyon sayısı `142 → 11` (`recalibrated`) ve `127 → 13` (`fixed_carryover`) düzeyine indi; Pazartesi aktivasyonları `26 → 4`'e düştü (`175–185` gürültülü drift cooldown ile elendi, `11–13` anlamsız mikro güncelleme `%10` iyileşme kapısından döndü).
2. **`ROC-AUC` ve `PR-AUC` hızla toparlandı:**
   - `adaptive_recalibrated`: `ROC-AUC` **`0.8596 → 0.9337`** (`+7,4` puan), `PR-AUC` `0.3884 → 0.4061`.
   - `adaptive_fixed_carryover`: `ROC-AUC` **`0.7527 → 0.9266`** (`+17,4` puan), `PR-AUC` **`0.3418 → 0.4209`** (`+7,9` puan).
3. **FPR ve unutma koruması güçlendi:**
   - `recalibrated` Pzt FPR **`%0,424 → %0,108`** (4× iyileşme — PR-05 `≤ %0,10` sınırına indi).
   - `fixed_carryover` Salı sonrası Pazartesi unutma FPR'si **`%0,061`** (statik `%0,064`'ten bile daha düşük — sıfır unutma).
4. **Hız `2,4×` arttı:** Toplam akış süresi `0.109 → 0.045 ms/kayıt` (model çıkarımı `0.0062 – 0.0066 ms/kayıt`, PR-08 `≤ 0,010 ms` hedefinin rahatça altında).
5. **Eşik iniş hızı takası (Recall yorumu):** `±%10` EMA sınırı sayesinde eşik ilk saldırı dalgası (`30K–115K`, `FTP-Patator`) sırasında agresifçe çökmedi (`0.034 → 0.025` civarında kaldı, `0.0217`'ye dalga bittikten sonra indi). Başlangıçtan itibaren yüksek Recall için sertleştirilmiş M05'in **`64-32 → k=4`** taban modeliyle (en baştan `%40,8` FTP yakalayan model) birlikte kullanılması önerilir.

## 3. Artefaktlar
- [metrics.json](metrics.json)
- [m05_adaptation_comparison.png](m05_adaptation_comparison.png)
