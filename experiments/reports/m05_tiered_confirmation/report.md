# M05 Zehirlenme Korumalı + 3-Basamaklı (Trafik Lambası) Alarm Sistemi — Plan, Deney Verileri ve Dezavantajlar

**Tarih:** 2026-12-25  
**Taban Model:** `bundle-e6-connection-history-log1p` (`connection_history_v1`, `log1p`, `18 → 64-32 → 8`, `seed = 42`)  
**Konfigürasyon:** [m05_tiered_q80.json](../../configs/m05_tiered_q80.json)  
**Test Koşucusu:** [evaluate_tiered_m05.py](../../runners/evaluate_tiered_m05.py)  
**Kod Modülleri:** [alarm_confirmation.py](../../../src/threshold/alarm_confirmation.py), [adaptive_model_pipeline.py](../../../src/application/adaptive_model_pipeline.py), [model_adapter.py](../../../src/adaptation/model_adapter.py), [calibrator.py](../../../src/threshold/calibrator.py)  
**Birim Test Doğrulaması:** `355 passed` ([test_tiered_alarm_confirmation.py](../../../tests/unit/test_tiered_alarm_confirmation.py) dahil)

---

## 1. Kullanılan Veriler ve Veri Politikası (SDD 9.1)

Tüm eğitim, kalibrasyon, eşik analizi ve canlı M05 akış testleri **yalnızca kilitli olmayan (açık)** CICIDS2017 kesitlerinde yapılmıştır:

| Kesit | Gün / Rol | Kayıt Sayısı | Sınıf Dağılımı | Durum |
|---|---|---:|---|---|
| `normal_training` | Pazartesi sabah (Eğitim) | `253.634` *(34 kopya elendi)* | `%100 BENIGN` | Açık |
| `normal_validation` | Pazartesi öğle (Erken durdurma) | `83.554` | `%100 BENIGN` | Açık |
| `normal_calibration` | Pazartesi öğleden sonra (Eşik kalibrasyonu & çapa) | `84.216` | `%100 BENIGN` | Açık |
| `previous_distribution_test` | Pazartesi geç öğleden sonra (Temiz gün FPR & unutma) | `105.734` | `%100 BENIGN` | Açık |
| `reference_validation` | Salı tüm gün (Saldırı tespit & akış testi) | `445.892` | `432.057 BENIGN` + `13.835 Saldırı` (`7.938 FTP-PATATOR`, `5.897 SSH-PATATOR`) | Açık |
| `adaptation_stream` | Çarşamba–Perşembe | `1.151.635` | *Açılmadı* | **MÜHÜRLÜ** |
| `final_test` | Cuma | `703.198` | *Açılmadı* | **MÜHÜRLÜ** |

---

## 2. Kök Neden Teşhisi: Eski M05 Neden Yalnızca %7 Yakalıyordu?

Kademeli eşik taraması (`Q99.9 → Q95.0` ve `0.00001 → 0.03442`) 3 temel sorunu ortaya çıkardı:

1. **Çok yüksek karar eşiği (`Q99.9 = 0.03442`):** Saldırıların büyük kısmı normal trafikten belirgin şekilde yüksek skor alsa da (`ROC-AUC = 0.965`), tekil `Q99.9` eşiğinin altında kalıyordu (`963 / 13.835 = %7,0`).
2. **Eşiği tek başına düşürmenin FP patlaması:** Tek-akış karar kuralında (`score > τ`) eşiği `0.0076`'ya indirmek tespiti `%73`'e çıkarırken Salı yanlış alarmlarını `15.129`'a (`%3,50`); `0.0030`'a indirmek `%99,6` tespitte `56.077` FP'ye (`%13,0`) fırlatıyordu.
3. **Sessiz adaptasyon zehirlenmesi (`Q95` güven eşiği sızıntısı):** Eski M05'te `confidence_threshold_q95 = 0.00557` değeri düşük skorlu `FTP-PATATOR` akışlarının (`~0.0032`) üstünde kaldığı için **3 ayrı aktif adaptasyon penceresine toplam `84` FTP saldırısı normal sanılarak sızdı**. Model bunlara fine-tune olunca **`1.653` FTP akışı normal trafik medyanına (`≤ 0.002`) çöktü**, `SSH` medyanı `-%37` düştü ve `ROC-AUC` `0.9650 → 0.9337`'ye geriledi.

---

## 3. Uygulanan Model Planı

Sistem iki birbirini tamamlayan yenilikten oluşur:

```mermaid
flowchart LR
    A["Ağ Akışı (18 Özellik, log1p)"] --> B["M03/M05 Autoencoder<br/>(18 → 64-32 → 8)"]
    B --> C["MSE Anomali Skoru s(x)"]
    C --> D{"3-Basamaklı Nedensel Onay<br/>(son 120 sn pencere, t_j ≤ t_i)"}
    D -->|"s(x) > τ_high (Kırmızı)"| R["KIRMIZI ALARM<br/>Anında tek akış"]
    D -->|"s(x) > τ_mid & kaynak ≥10 (%40+)<br/>veya hedef DDoS ≥3 IP (%40+)"| O["TURUNCU ALARM<br/>Karışık trafik / PortScan / DDoS"]
    D -->|"s(x) > τ_low & kaynak ≥15 (%95+)"| Y["SARI ALARM<br/>Düşük skorlu yoğun saldırı"]
    D -->|"Diğer"| N["NORMAL"]
    O --> F["Burst Kilidi:<br/>Saldırı penceresinde M05 adaptasyonunu dondur"]
    Y --> F
    C -->|"M04 ADWIN Drift +<br/>Q80 Güven Eşiği (≤0.0016)"| M["M05 Güvenli Fine-Tuning<br/>(lr=5e-5, 3 epoch, replay 1.5x)"]
    F -.-> M
```

### A) M05 Zehirlenme Koruması (Anti-Poisoning)
- **`confidence_quantile = 0.80`** *(eski `0.95` yerine → güven sınırı `0.00557 → 0.00158`; tüm FTP akışlarının altında kalır, sızıntı `84 → 0`)*
- **`threshold_min_confidence_ratio = 0.70`** *(Q80 ile uyumlu)*, **`threshold_max_anomaly_ratio = 0.02`** *(eski `%5` yerine `%2`)*
- **`adapt_lr = 5e-5`**, **`adapt_max_epochs = 3`**, **`replay_mix_ratio = 1.5`** *(daha yumuşak ve unutma dirençli güncelleme)*
- **Onaylı Burst Kilidi (`freeze_adaptation_on_confirmed_burst = True`):** Yalnızca Turuncu/Sarı onaylı saldırı kümeleri sırasında adaptasyon penceresi dondurulur; tekil Kırmızı uç değerler normal drift adaptasyonunu engellemez.

### B) 3-Basamaklı (Trafik Lambası) Nedensel Alarm Katmanı
Tüm eşikler saldırı etiketi kullanılmadan, yalnızca Pazartesi `normal_calibration` kuantillerinden türetilir ve her akış yalnızca geçmiş/mevcut akışlara (`t_j ≤ t_i`, son `120 sn`) bakarak karar verir:

| Katman | Eşik (Dengeli / Tam) | Kural | Hedeflediği Saldırı Tipi |
|---|---|---|---|
| **Kırmızı** *(Tek Akış)* | `Q99.95` / `Q99.9` (`0.0446` / `0.0344`) | `score > τ_high` (anında) | 1–2 paketlik aşırı zero-day saldırıları |
| **Turuncu** *(Kaynak)* | `Q98.0` / `Q97.5` (`0.0096` / `0.0085`) | Aynı `source_ip`, son `120s`'de `≥ 10` ihlal ve `≥ %40` oran | Karışık trafikli virüslü bilgisayarlar, PortScan, Brute-Force, DoS |
| **Turuncu-DDoS** *(Hedef)* | `Q98.0` / `Q97.5` (`0.0096` / `0.0085`) | Aynı `(dst_ip, dst_port, proto)`, `≥ 3` farklı IP, `≥ 10` ihlal, `≥ %40` oran | Çok kaynaklı dağıtık DDoS |
| **Sarı** *(Yoğun)* | `Q89.0` / `Q88.0` (`0.0030` / `0.0028`) | Aynı `source_ip`, son `120s`'de `≥ 15` ihlal ve `≥ %95` oran | Düşük skorlu yoğun saldırı dalgaları (ör. alt-bant FTP-Patator) |

---

## 4. Canlı Uçtan Uca Deney Sonuçları

### Ana Karşılaştırma Tablosu

| Profil | Yakalanan Saldırı (`13.835`) | Recall | `FTP` (`7.938`) | `SSH` (`5.897`) | Salı `FP` (`432K`) | Salı FPR | Pzt `FP` (`105K`) | Pzt FPR | Precision | F1 | ROC-AUC | Salı Akt. / Donma | Çöken FTP (`≤0.002`) | Hız (`ms/kayıt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Eski M05 (`Q99.9` tek eşik)** | `963` | `%7,0` | `870` (`%11,0`) | `93` (`%1,6`) | `1.825` | `%0,42` | `114` | `%0,11` | `%34,5` | `0.1159` | `0.9337` | `11 / 0` | **`1.653`** | `0.057` |
| **2 Basamaklı (`Kır + Tur`)** | `10.099` | `%73,0` | `4.413` (`%55,6`) | `5.686` (`%96,4`) | `2.549` | `%0,59` | `338` | `%0,32` | `%79,8` | `0.7627` | `0.9611` | `6 / 33` | **`0`** | `0.058` |
| **3 Basamaklı Tam (`Q99.9 / Q97.5 / Q88`)** | **`13.648`** | **`%98,6`** | **`7.927` (`%99,9`)** | **`5.721` (`%97,0`)** | `3.112` | `%0,72` | `400` | `%0,38` | `%81,4` | `0.8922` | **`0.9618`** | `6 / 36` | **`0`** | `0.055` |
| **3 Basamaklı Dengeli (`Q99.95 / Q98.0 / Q89`)** | **`13.409`** | **`%96,9`** | **`7.927` (`%99,9`)** | `5.482` (`%93,0`) | **`2.464`** | **`%0,57`** | **`278`** | **`%0,26`** | **`%84,5`** | **`0.9027`** | **`0.9618`** | `6 / 33` | **`0`** | **`0.054`** |

### Katman Bazlı Katkı Dağılımı (`uc_basamak_dengeli` — Salı `reference_validation`)

| Katman | Toplam Alarm | Yakalanan Saldırı (`TP`) | `FTP` Katkısı | `SSH` Katkısı | Yanlış Alarm (`FP`) | Pzt Temiz Gün `FP` |
|---|---:|---:|---:|---:|---:|---:|
| **Kırmızı** *(Tek Akış)* | `871` | `329` | `329` | `0` | `542` | `52` |
| **Turuncu** *(Kaynak ≥ %40)* | `9.635` | **`8.580`** | `4.060` | `4.520` | `1.055` | `150` |
| **Turuncu-DDoS** *(Hedef ≥ 3 IP)* | `59` | `13` | `0` | `13` | `46` | `12` |
| **Sarı** *(Kaynak ≥ %95)* | `5.308` | **`4.487`** | `3.538` | `949` | `821` | `64` |
| **Normal (Kaçan / Doğru Normal)** | `430.019` | `426` *(kaçan)* | `11` | `415` | `429.593` *(TN)* | `105.456` *(TN)* |

---

## 5. Modelin Dezavantajları, Sınırlılıkları ve Riskleri

Bu mimarinin güçlü performansının yanında, hem üretim hem tez savunması açısından şeffaf biçimde bilinmesi gereken **5 temel sınırlılık** vardır:

1. **İlk `10–15` akışlık tespit gecikmesi (Turuncu ve Sarı katmanlar):**
   - Kırmızı katman tek akışta sıfır gecikmeyle alarm üretir; ancak orta/düşük skorlu saldırılar için Turuncu katman `10`, Sarı katman `15` şüpheli akış birikmesini bekler. Çok kısa süreli (`3–8` akışlık) ve düşük skorlu gizli saldırılar bu eşiklere ulaşmadan geçebilir.
2. **Temiz gün (Pazartesi) FPR'sinin PR-05 (`≤ %0,10`) hedefini hafifçe aşması:**
   - Eski tek-eşikli sistemde `%0,11` olan Pazartesi FPR, 3 basamaklı dengeli profilde **`%0,26`** (`278 / 105.734`), tam profilde **`%0,38`** (`400 / 105.734`) düzeyindedir (bunun `150`'si Turuncu, `64`'ü Sarı, `52`'si Kırmızı, `12`'si DDoS kanalından gelir). Operasyonel olarak düşük olsa da sıkı `≤ %0,10` bütçesi için ek ayar veya darboğaz daraltma (`k=4`) gerekir.
3. **Sarı katmanın (`r ≥ %95`) "saf saldırgan IP" varsayımı ve eşik uçurumu hassasiyeti:**
   - Sarı katman yalnızca saldırı üreten bir makinede (`172.16.0.1` gibi) `%99,9` FTP yakalama sağlar. Normal internet trafiğiyle birlikte düşük skorlu saldırı üreten ele geçirilmiş bir iç kullanıcı bilgisayarında oran `%95`'in altında kalır (bu durumda yalnızca Turuncu ve Kırmızı koruma sağlar).
   - Ayrıca `Q89 (0.0030) → Q90.3 (0.0033)` arasında `FTP-PATATOR` alt kümesi keskin bir eşik uçurumu oluşturur; dağılım kaymasına karşı `Q88` (`0.0028`) daha güvenli marj sunar.
4. **IP değiştirme (IP spoofing) saldırılarına karşı kaynak sayacının zayıflaması:**
   - Turuncu ve Sarı katmanlar `source_ip` bazlıdır. Saldırgan her akışta farklı sahte IP kullanırsa kaynak sayaçları dolmaz; bu senaryoda tespit yükü yalnızca **Kırmızı katmana** ve tek hedefe yönelen **Turuncu-DDoS hedef kanalına** kalır.
5. **Genelleme henüz mühürlü günlerde doğrulanmadı ve flow-bazlı görünürlük sınırı mevcut:**
   - Şu ana kadar yalnızca Salı'daki brute-force saldırıları (`FTP-PATATOR`, `SSH-PATATOR`) görüldü; mühürlü `adaptation_stream` (Çarşamba–Perşembe) ve `final_test` (Cuma) kesitlerindeki `DoS`, `DDoS`, `PortScan`, `Bot`, `WebAttack` ve `Infiltration` performansı henüz ölçülmedi.
   - Ayrıca sistem paket yükünü (payload) incelemeyen flow-bazlı bir IDS olduğu için, akış istatistikleri normal HTTP'den ayrışmayan tek paketlik uygulama katmanı saldırılarını (SQLi/XSS) yakalamada doğal bir tavan bulunur.

---

## 6. Önerilen Sonraki Adımlar

1. **Darboğaz küçültme (`64-32 → k=4`) + 3-Basamaklı M05 testi:** Pazartesi FPR'sini `%0,26`'dan `%0,10` PR-05 sınırına yaklaştırmak ve skor ayrışmasını daha da büyütmek.
2. **Sarı katman eşik senkronizasyonu:** M05 uzun süreli dağılım kayması yaşadığında (`adaptation_stream` boyunca) `tau_high`, `tau_mid` ve `tau_low` eşiklerinin yeni normal pencereye göre birlikte EMA ile güncellenmesini test etmek.
3. **Nihai değerlendirme:** Tüm parametreler kilitli olmayan veride dondurulduktan sonra mühürlü `adaptation_stream` ve `final_test` kesitlerini tek seferde açıp farklı zero-day saldırı ailelerindeki gerçek genellemeyi raporlamak.

---

## 7. Artefaktlar ve Tekrar Çalıştırma (Reproducibility)

### Tek Komutla Çalıştırma (Başka Bilgisayarda)
1. Ham CICIDS2017 arşivi `data/raw/cicids2017/GeneratedLabelledFlows.zip` konumunda olmalı ve `python -m scripts.split_dataset` çalıştırılmış olmalıdır.
2. Eğitilmiş temel model paketi (`39 KB`) doğrudan repoya dahil edilmiştir: `experiments/reports/m05_tiered_confirmation/base_bundle_k8_store/`.
3. Aşağıdaki tek komut eksik önbellekleri (`artifacts/experiments/`) kilitli olmayan kesitlerden otomatik üretip tüm 4 profili ve grafiği yeniden oluşturur:
   ```bash
   python -m experiments.runners.evaluate_tiered_m05
   ```

### Dosyalar
- [base_bundle_k8_store/](base_bundle_k8_store/) *(Eğitilmiş temel `18 → 64-32 → 8` model ağırlıkları + ön işleme + eşik, `39 KB`)*
- [metrics.json](metrics.json) *(Canlı 3-basamaklı M05 tam metrik çıktısı)*
- [tiered_m05_results.png](tiered_m05_results.png) *(Eski M05 vs. 2-Basamaklı vs. 3-Basamaklı karşılaştırma ve ışık dağılımı)*
- [m05_threshold_sweep.png](m05_threshold_sweep.png) *(Kademeli eşik düşürme ve zehirlenme kök neden analizi)*
- [lowest_threshold_sweep.png](lowest_threshold_sweep.png) *(En düşük eşikten yukarı tarama ve altın pencere analizi)*
