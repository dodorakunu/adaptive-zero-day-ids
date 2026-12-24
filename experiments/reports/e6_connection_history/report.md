# E6 (`connection_history_v1`, `log1p`) Değerlendirme ve Darboğaz Ablasyonu Raporu

**Tarih:** 2026-12-24  
**Taban Commit:** `origin/experiment/e6-connection-history` (`07870cb`)  
**Veri Politikası (SDD 9.1):** Yalnızca `normal_training`, `normal_validation`, `normal_calibration`, `previous_distribution_test` ve `reference_validation` kesitleri kullanılmıştır. `adaptation_stream` ve `final_test` **mühürlü** tutulmuştur.

---

## 1. Varsayılan E6 (`18 → 64-32 → 8`) Değerlendirme Özeti

- **Özellik profili:** `connection_history_v1` (`log1p`, 9 temel sayısal + 6 nedensel bağlantı geçmişi sayacı + 3 one-hot protokol = `18` boyut)
- **Eğitim:** 50 epoch (`best_epoch = 50`, `best_val_loss = 0.001467`, `seed = 42`)
- **Kalibrasyon (`normal_calibration`, 84.216 kayıt):** $\tau_0 = Q_{0.999} = 0.034420$
- **Pazartesi öğleden sonra (`previous_distribution_test`, 105.734 BENIGN):** `FPR = %0,064` (`FP = 68`), `inference = 0.000725 ms/kayıt`
- **Salı (`reference_validation`, 432.057 BENIGN + 13.835 saldırı):**
  - `ROC-AUC = 0.9650`, `PR-AUC = 0.4990`, `FPR = %0,200` (`FP = 864`)
  - `Recall = %6,67` (`FTP-Patator %9,79`, `SSH-Patator %2,48`), `Precision = %51,65`, `F1 = 0.1182`

---

## 2. Kademeli Eşik Taraması (`18 → 64-32 → 8`)

| Eşik Adımı | Değer | Pzt FPR | Salı FPR | Salı FP | Recall | FTP | SSH | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.00×τ₀` (`cal Q99.9`) | `0.03442` | `%0,06` | `%0,20` | `864` | `%6,7` | `%9,8` | `%2,5` | `%51,7` | `0.1182` |
| `0.80×τ₀` | `0.02754` | `%0,09` | `%0,36` | `1.546` | `%30,4` | `%48,5` | `%6,1` | `%73,1` | `0.4295` |
| `0.60×τ₀` *(SDD `[0.5τ₀, 2τ₀]` içinde)* | `0.02065` | `%0,21` | `%0,61` | `2.629` | `%48,2` | `%50,7` | `%44,8` | `%71,7` | `0.5763` |
| `0.50×τ₀` *(SDD alt sınırı)* | `0.01721` | `%0,38` | `%0,85` | `3.678` | `%50,5` | `%51,1` | `%49,7` | `%65,5` | `0.5704` |
| `prev Q99.0` | `0.01188` | `%1,00` | `%1,65` | `7.146` | `%54,8` | `%54,2` | `%55,7` | `%51,5` | `0.5312` |
| `0.29×τ₀` *(Salı maks. F1)* | `0.01010` | `%1,47` | `%2,32` | `10.042` | `%71,8` | `%55,8` | `%93,4` | `%49,7` | `0.5877` |

---

## 3. Darboğaz Genişliği Ablasyonu (7 Mimari)

| Mimari | `val_loss` | ROC-AUC | PR-AUC | `cal Q99.9` (Pzt / Salı FPR) | `cal Q99.9` Recall (FTP / SSH) | `cal Q99.9` F1 | `cal Q99.5` Salı FPR / Rec / F1 | `cal Q99.0` Salı FPR / Rec / F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64-32 → k=8` | `0.00147` | **`0.9650`** | `0.4990` | `%0,06` / `%0,20` | `%6,7` (`%9,8` / `%2,5`) | `0.1182` | `%0,86` / **`%50,6`** / `0.5702` | `%1,29` / `%52,9` / `0.5473` |
| **`64-32 → k=4`** | `0.01299` | `0.9644` | **`0.5045`** | **`%0,09` / `%0,16`** | `%23,4` (`%40,8` / `%0,0`) | `0.3645` | `%0,77` / `%48,0` / `0.5588` | `%1,54` / `%53,6` / `0.5315` |
| `64-32 → k=3` | `0.02030` | `0.9534` | `0.4812` | `%0,12` / `%0,31` | **`%29,7`** (`%50,5` / `%1,7`) | **`0.4270`** | `%0,90` / `%31,7` / `0.3961` | `%1,76` / `%37,3` / `0.3874` |
| `64-32 → k=2` | `0.03888` | `0.9636` | `0.4815` | `%0,14` / `%0,14` | `%1,0` (`%1,7` / `%0,0`) | `0.0189` | **`%0,66`** / `%49,5` / **`0.5823`** | `%1,42` / `%51,7` / `0.5270` |
| `32-16 → k=4` | `0.01940` | `0.9501` | `0.3997` | `%0,06` / `%0,26` | `%2,6` (`%2,6` / `%2,6`) | `0.0473` | `%0,74` / `%34,1` / `0.4337` | `%1,47` / `%51,3` / `0.5205` |
| `32-16 → k=3` | `0.02589` | `0.9392` | `0.3612` | `%0,09` / `%0,45` | `%3,2` (`%2,9` / `%3,6`) | `0.0546` | `%1,02` / `%49,8` / `0.5487` | `%1,67` / `%50,4` / `0.4972` |
| `32-16 → k=2` | `0.05695` | `0.9597` | `0.4898` | `%0,05` / `%0,13` | `%0,1` (`%0,1` / `%0,0`) | `0.0010` | `%0,55` / `%39,9` / `0.5086` | **`%1,01`** / **`%64,7`** / **`0.6593`** |

### Temel Bulgular
1. Gizli katmanları koruyup yalnızca darboğazı daraltmak (`64-32 → k=4`) sıkı `Q99.9` rejiminde en iyi dengeyi verir (`PR-03 ≥ 0.96`, `PR-05 Pzt FPR ≤ %0,1`, en yüksek `PR-AUC = 0.5045`, `Recall %6,7 → %23,4`).
2. Gizli katmanları küçültmek (`32-16`) E6'nın 6 bağlantı sayacında underfitting'e yol açar.
3. Tüm 7 mimaride `FTP-Patator` `~%50–52` tavanına çarpmaktadır; bu sınır mimariden çok özellik temsilinden kaynaklanmaktadır.

## 4. Artefaktlar
- [metrics.json](metrics.json)
- [bottleneck_ablation.json](bottleneck_ablation.json)
- `figures/bottleneck_comparison.png`, `figures/ref_score_distribution.png`, `figures/ref_roc_curve.png`, `figures/ref_pr_curve.png`, `figures/ref_attack_detection.png`
