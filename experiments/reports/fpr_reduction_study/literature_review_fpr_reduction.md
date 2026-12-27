# Saldırı Tespit Sistemlerinde (IDS) False Positive (Yanlış Alarm) Düşürme Teknikleri: Literatür Taraması

> [!NOTE]
> Bu literatür taraması, **Adaptive Zero-Day IDS** (Autoencoder tabanlı, akış-düzeyinde, kavram kaymasına duyarlı anomali tespit sistemi) bağlamında hakemli temel ve güncel çalışmaları (IEEE S&P, ACM CCS, NDSS, USENIX Security, ACM SIGKDD, ICML, ICLR, ACM TISSEC, Annals of Statistics) kapsayacak şekilde hazırlanmıştır.

---

## 1. Problemin Matematiksel ve Operasyonel Kökeni

Anomali tabanlı Saldırı Tespit Sistemlerinin (A-NIDS) gerçek ağlarda en büyük tıkanıklığı **yüksek yanlış alarm oranıdır (False Positive Rate — FPR)**. Literatürde bu sorunun teorik temeli iki kurucu çalışmayla ortaya konmuştur:

1. **Taban Oranı Yanılgısı (Base-Rate Fallacy — Axelsson, 2000):**
   Gerçek kurumsal ağlarda saldırı akışları ($I$), normal akışlara ($\neg I$) kıyasla son derece nadirdir ($P(I) \ll P(\neg I)$). Bayes teoremine göre bir alarm üretildiğinde bunun gerçekten saldırı olma olasılığı:
   $$P(I \mid A) = \frac{P(I) \cdot P(A \mid I)}{P(I) \cdot P(A \mid I) + P(\neg I) \cdot P(A \mid \neg I)}$$
   Normal trafik saldırıların $1.000$–$100.000$ katı olduğu için, görünüşte çok küçük bir yanlış alarm oranı bile (ör. $P(A \mid \neg I) = 0.005$, yani `%0,5`) üretilen alarmların çoğunluğunun yanlış alarm olmasına ve SOC ekiplerinde **alarm yorgunluğuna (alert fatigue)** yol açar.

2. **Kapalı Dünya Varsayımı ve Asimetrik Maliyet (Sommer & Paxson, 2010):**
   Makine öğrenmesi modelleri genellikle sabit ve temiz bir "kapalı dünya" dağılımı varsayar. Oysa gerçek ağ trafiği sürekli değişen, yüksek varyanslı, nadir ama meşru protokol istisnaları ve ani yük artışları (*flash crowds*) barındıran bir "açık dünyadır". Sommer ve Paxson, operasyonel IDS tasarımında **düşük FPR'nin birincil tasarım kısıtı** olarak ele alınması ve anlamsal boşluğun (*semantic gap*) daraltılması gerektiğini vurgular.

---

## 2. False Positive Düşürme Teknikleri Taksonomisi

Literatürdeki yöntemler, verinin IDS hattındaki yaşam döngüsüne göre **6 ana kategoriye** ayrılır:

```mermaid
flowchart LR
    A["Ham Ağ Trafiği"] --> B["1. Ön-İşleme &<br/>Bağlamsal Özellikler"]
    B --> C["2. Model & Temsil<br/>İyileştirmesi"]
    C --> D["3. Dinamik & İstatistiksel<br/>Eşikleme"]
    D --> E["5. Alarm Korelasyonu &<br/>Zaman/Varlık Onayı"]
    E --> F["6. XAI & Analist<br/>Geri Bildirimi"]
    C -.-> G["4. Concept Drift &<br/>Güvenli Adaptasyon"]
    G -.-> C
    G -.-> D
```

---

### Kategori 1: Ön-İşleme, Özellik Mühendisliği ve Bağlamsal Temsil *(Pre-Detection)*

Yanlış alarmların önemli bir bölümü, tekil akış özelliklerinin normal ve saldırı sınıfları arasında örtüşmesinden veya ağır kuyruklu (*heavy-tailed*) değişkenlerin yeniden yapılandırma hatasını (MSE) şişirmesinden kaynaklanır.

- **Akan Zaman-Penceresi İstatistikleri (AfterImage — Mirsky et al., NDSS 2018):** *Kitsune* çerçevesi, ham paket/akış değerleri yerine `source_ip`, `(src_ip, dst_ip)` ve `(dst_ip, dst_port)` kanallarında üstel sönümlü (*damped incremental*) istatistikler çıkararak bağlamı özelliğe gömer.
- **Frekans Alanı Temsili (Whisper — Fu et al., ACM CCS 2021):** Zaman alanındaki anlık trafik sıçramalarının yarattığı gürültüyü azaltmak için ardışık akışları frekans alanına (DFT) dönüştürerek sınırlı bilgi kaybıyla yüksek hızda ve düşük yanlış alarmlı tespit sağlar.
- **Akış Etkileşim Grafları (HyperVision — Fu et al., NDSS 2023):** Şifreli trafikte paket yükü görünmediğinde, bellek içi kompakt etkileşim grafları üzerinden yapısal bağlantısallık ve seyrekliği inceleyerek tekil normal sapmaları gerçek saldırı desenlerinden ayırır.
- **Gürültülü Özellik Eleme ve `log1p` / Dayanıklı Ölçekleme:** Yüksek varyanslı, ağır kuyruklu akış metriklerinin (ör. `Flow Bytes/s`, `Flow Duration`) logaritmik sıkıştırma ve özellik seçimiyle kararlılaştırılması, Autoencoder'ın benign uç noktalardaki MSE sıçramalarını belirgin biçimde düşürür.

---

### Kategori 2: Model Mimarisi ve Temsil Öğrenmesi *(In-Detection)*

Tek bir standart MSE-Autoencoder, normal trafiğin çok-modlu (*multi-modal*) yapısını tek bir gizli uzayda sıkıştırırken nadir ama zararsız modları yüksek hatayla yeniden üretir.

- **Gizli Uzay + Yeniden Yapılandırma Birleşik Yoğunluğu (DAGMM — Zong et al., ICLR 2018):** Yalnızca yeniden yapılandırma hatasına (MSE) bakmak yerine, Autoencoder'ın gizli vektörü $z$ ile yeniden yapılandırma hatalarını uçtan uca bir **Gaussian Mixture Model (GMM)** içine besler. Böylece çok-modlu normal trafik kümeleri ayrı bileşenlerle modellenir ve nadir normal modlardaki FP azalır.
- **Tek-Sınıf Kompakt Küre Öğrenimi (Deep SVDD — Ruff et al., ICML 2018):** Yardımcı bir yeniden yapılandırma görevi yerine doğrudan normal veriyi gizli uzayda en küçük hacimli hiper-küreye sıkıştıran bir amaç fonksiyonu optimize eder; normal trafiğin etrafındaki gereksiz boşluğu daraltarak karar sınırını keskinleştirir.
- **Hafif Autoencoder Topluluğu (KitNET — Mirsky et al., NDSS 2018):** Özellikleri korelasyonlarına göre kümelere bölüp her küme için küçük bir Autoencoder eğitir; çıktı katmanındaki ikinci bir Autoencoder tüm alt-hataların RMSE değerlerini doğrusal olmayan biçimde birleştirir. Tek bir gürültülü özelliğin tüm skoru patlatmasını önler.
- **Düzenlileştirilmiş Autoencoder'lar (Sparse / Denoising / Dar Darboğaz):** $L_1$ seyreklik, gürültü giderme veya daraltılmış darboğaz (*bottleneck*) kapasitesi, modelin gürültü ezberlemesini azaltıp normal dağılımın çekirdeğini daha dar tutar.
- **İki Aşamalı Hibrit Mimariler (AE + Hafif Sınıflandırıcı / Filtre):** Yüksek yakalamalı (yüksek recall) denetimsiz Autoencoder birinci elek görevi görür; yalnızca şüpheli bulunan akışlar ikinci aşamada bağlamsal veya hafif denetimli bir doğrulayıcıya gönderilerek bilinen zararsız uç durumlar elenir *(not: sıfır-gün genellemesini korumak için ikinci aşamanın saldırı imzasına aşırı bağımlı olmamasına dikkat edilmelidir)*.

---

### Kategori 3: İstatistiksel, Bağlama Duyarlı ve Garantili Eşikleme *(Dynamic Thresholding)*

Sabit ve tek bir global eşik ($\tau$), farklı protokollerin ve gün içi trafik değişimlerinin doğal varyansını taşıyamaz.

- **Aşırı Değer Teorisi — Peaks-Over-Threshold (SPOT & DSPOT — Siffer et al., ACM SIGKDD 2017):**
  - Dağılım varsayımı (ör. Gauss) yapmadan, yalnızca başlangıç eşiğinin üzerindeki **kuyruk (tail) davranışını** Genelleştirilmiş Pareto Dağılımı (GPD) ile modeller.
  - Operatör keyfi bir MSE eşiği yerine doğrudan hedeflenen **yanlış alarm risk seviyesini ($q$)** verir.
  - **DSPOT**, yerel kayan ortalama üzerinden göreli sapmaları modelleyerek *concept drift* altında eşiği dinamik biçimde yukarı/aşağı taşır.
- **Conformal Prediction ve Garantili FPR/FDR Kontrolü (Bates et al., Annals of Statistics 2023):**
  - Kalibrasyon setinden hesaplanan **conformal p-değerleri** ile dağılımdan bağımsız (*distribution-free*) ve sonlu örneklemde matematiksel olarak garantili yanlış alarm (Type-I hata / FDR) üst sınırı sunar.
- **Belirsiz Örnekleri Reddetme / Karantina (TRANSCENDENT — Barbero et al., IEEE S&P 2022):**
  - Conformal değerlendiriciler (*ICE / CCE*) kullanarak modelin güvenilirliğinin düştüğü kaymalı (*drifting*) örnekleri tespit eder.
  - Zoraki bir "saldırı/normal" kararı verip yanlış alarm üretmek yerine düşük güvenli örnekleri **reddet ve karantinaya al (*reject & quarantine*)** politikasıyla analiste veya ikincil incelemeye yönlendirir.
- **Protokol, Servis ve Zamana Duyarlı Eşikleme (Per-Protocol / Context-Aware Thresholding):**
  - `TCP`, `UDP`, `DNS`, `HTTP/HTTPS`, `SSH` gibi protokollerin normal MSE dağılımları birbirinden mertebe farkıyla ayrılır. Tek bir global eşik yerine **protokol veya hedef servis grubuna özel eşikler** ($\tau_{\text{TCP}}, \tau_{\text{UDP}}, \tau_{\text{DNS}}$) ve saat/yük bağlamı kullanmak, en az ek maliyetle en yüksek FP düşüşü sağlayan pratik yaklaşımlardan biridir.

---

### Kategori 4: Kavram Kayması (Concept Drift) ve Zehirlenme Korumalı Adaptasyon

Normal ağ trafiği günler ve haftalar içinde kaydıkça sabit modellerde yanlış alarmlar birikir. Ancak kontrolsüz çevrimiçi eğitim, **model zehirlenmesi (poisoning)** ve **felaket unutma (catastrophic forgetting)** yoluyla hem saldırı kaçırmaya hem eski normal trafikte yeni FP'lere yol açar.

- **İstatistiksel Kayma Algılama (ADWIN — Bifet & Gavaldà, SIAM SDM 2007):** Sabit pencere tahmini yerine pencere boyutunu istatistiksel sınır garantileriyle otomatik büyüten/küçülten kayma algılayıcı.
- **Örnek Bazlı Kayma Tespiti ve Açıklama (CADE — Yang et al., USENIX Security 2021):** Toplu pencere kayması yerine kontrastif temsil öğrenimiyle hangi tekil akışların dağılım dışına (OOD) çıktığını belirler ve mesafe tabanlı açıklamayla *zararsız kayma* ile *yeni saldırı* ayrımına yardımcı olur.
- **Güvenli Çevrimiçi Adaptasyon İlkeleri:** Yalnızca yüksek güvenli normal örneklerin (ör. dar güven kuantili `Q80` altı) adaptasyon havuzuna alınması, onaylı saldırı dalgalarında adaptasyonun dondurulması, **Replay Buffer** ile eski normal dağılımın unutulmasının engellenmesi ve yeni eşiklerin EMA + adım sınırı + güvenlik bandıyla kademeli güncellenmesi.

---

### Kategori 5: Tespit Sonrası Alarm Korelasyonu, Kümeleme ve Çok-Basamaklı Onay *(Post-Detection)*

Gerçek saldırılar (PortScan, Brute-Force, DoS, DDoS, lateral movement) çoğunlukla zaman ve varlık boyutunda kümelenirken, zararsız anomali kaynaklı FP'ler büyük ölçüde izole veya düşük oranlı tekil sıçramalardır.

- **Model Tabanlı Alarm Korelasyonu (Salah, Maciá-Fernández & Díaz-Verdejo, Computer Networks 2013):** Ham alarmların normalizasyon, tekilleştirme, benzerlik bazlı toplulaştırma (*aggregation*), çok adımlı senaryo birleştirme ve önceliklendirme aşamalarından geçirilmesi.
- **İmza ve Anomali Tabanlı Sistemlerde Yanlış Alarm Azaltma (Hubballi & Suryanarayanan, Computer Communications 2014):** Veri madenciliği, alarm kümeleme (SOM, K-Means), bağlam doğrulama (*vulnerability / topology verification*) ve kural rafinasyonu ile tekrarlayan gürültü kaynaklarının bastırılması.
- **Varlık-Zaman Toplulaştırma ve Çok-Basamaklı Onay (Entity-Time / Tiered Confirmation):** Tekil uç noktalarda anında alarm (sıfır gecikme), orta/düşük skorlu bölgelerde ise aynı kaynak IP veya hedef servis üzerinde kayar zaman penceresinde minimum sayı + oran şartı aranması (izole benign sıçramaları süzerek FP'yi mertebe bazında düşürür).

---

### Kategori 6: XAI Destekli ve İnsan Döngülü (Human-in-the-Loop) Alarm Süzme

- **Adaptif Alarm Sınıflandırma (ALAC — Pietraszek, RAID 2004):** Analistlerin gerçek/yanlış alarm geri bildirimlerinden çevrimiçi öğrenen ve zamanla tekrarlayan yanlış alarm desenlerini otomatik bastıran kurucu *human-in-the-loop* yaklaşım.
- **Açıklanabilir Yapay Zekâ ile Kök Neden Süzme (SHAP, LIME, Integrated Gradients):** Her alarmın hangi özellik sapmalarından kaynaklandığını görünür kılar. Tekrarlayan FP kümelerinde ortak tetikleyici özellikler (ör. belirli bir yedekleme sunucusunun `bwd_bytes` artışı veya `ICMP/DNS` kısa akışları) hızla tespit edilerek model, özellik profili veya bağlam kuralları hedefli biçimde iyileştirilebilir.

---

## 3. Yöntemlerin Karşılaştırmalı Özeti

| Teknik / Yaklaşım | Temel Literatür | Aşama | FP Düşürme Mekanizması | Zero-Day Recall Riski | Gerçek Zamanlı Maliyet |
|---|---|---|---|---|---|
| **Bağlamsal / Pencere Özellikleri** | Mirsky et al. (2018), Fu et al. (2021, 2023) | Ön-İşleme | Normal/saldırı ayrımını doğrudan özellik uzayında açar | Düşük | Düşük–Orta |
| **DAGMM / Deep SVDD / KitNET** | Zong et al. (2018), Ruff et al. (2018), Mirsky et al. (2018) | Model | Çok-modlu normali ve gizli uzay yoğunluğunu modeller | Düşük | Orta |
| **SPOT / DSPOT (EVT)** | Siffer et al. (2017) | Eşikleme | Kuyruk dağılımını GPD ile modelleyip hedef risk $q$ sağlar | Düşük–Orta | Çok Düşük |
| **Conformal p-values / TRANSCENDENT** | Bates et al. (2023), Barbero et al. (2022) | Eşikleme / Karantina | Sonlu örneklem FPR/FDR garantisi + belirsizleri reddetme | Düşük | Düşük–Orta |
| **Per-Protocol / Context-Aware Eşik** | Çoklu NIDS çalışmaları | Eşikleme | Protokol/servis bazlı farklı normal varyansları ayırır | Çok Düşük | Çok Düşük |
| **ADWIN + Güvenli Adaptasyon / CADE** | Bifet & Gavaldà (2007), Yang et al. (2021) | Adaptasyon | Normal trafik kaymasını model/eşiğe zehirlenmeden yansıtır | Orta *(kilit şart)* | Düşük–Orta |
| **Alarm Korelasyonu & Burst Onayı** | Salah et al. (2013), Hubballi & Suryanarayanan (2014) | Tespit Sonrası | İzole benign sıçramaları eler, sürdürülen kümeleri onaylar | Düşük–Orta *(1–2 paketlik düşük skorlu saldırı)* | Çok Düşük |
| **ALAC & XAI (IG / SHAP)** | Pietraszek (2004), güncel XAI-IDS çalışmaları | Operasyon / Analist | Tekrarlayan benign FP desenlerini kök nedenle eler | Çok Düşük | Orta *(yalnızca alarmlarda)* |

---

## 4. Bizim Projemizle (`adaptive-zero-day-ids`) Eşleştirme ve Somut İyileştirme Fırsatları

### A) Projemizde Halihazırda Uygulanan Literatür Teknikleri
Mevcut ana sistemimiz (**Tam — Adaptif (Median)**) bu taksonominin 6 katmanından 5'ini halihazırda birleştiriyor:
- **Katman 1:** `connection_history_v1` (5 dk / 15 dk bağlantı geçmişi — *AfterImage* mantığına benzer) + `log1p` dönüşümü.
- **Katman 3 & 4:** ADWIN (Bifet & Gavaldà, 2007) + Replay Buffer + `Q80` anti-poisoning + anti-forgetting zarfı + katmana özel asimetrik *median-scaled* adaptif eşikler.
- **Katman 5:** 3-Basamaklı Nedensel Alarm Onayı (Kırmızı tek-akış, Turuncu kaynak/DDoS oranı, Sarı yoğunluk) + onaylı burst kilidi.
- **Katman 6:** Anomaliler için Integrated Gradients (M07) XAI açıklamaları ve M09 operatör paneli.

### B) Mevcut Durum ve En Yüksek Etki Yaratacak 4 Literatür Önerisi

> [!IMPORTANT]
> Açık veride **Tam — Adaptif (Median)** `%99,09` saldırı yakalamaya ulaşırken, Pazartesi temiz gün FPR'si **`%0,41`** (`436 / 105.734`, **Dengeli** profilde `%0,26`–`%0,31`) seviyesindedir. PR-05 (`≤ %0,10` temiz gün FPR) hedefine yaklaşmak için literatürden projemize en az maliyetle entegre edilebilecek 4 somut adım:

1. **Protokol / Servis Bazlı Tiered Eşikleme *(En Hızlı & En Yüksek Getiri)*:**
   - Mevcut 3 eşik (`tau_high, tau_mid, tau_low`) tüm protokoller için global tek bir dağılımdan hesaplanıyor. Oysa `TCP (6)`, `UDP (17)` (özellikle DNS/53) ve diğer protokollerin normal MSE dağılımları farklıdır.
   - Pazartesi `normal_calibration` setinde protokol grubu bazlı (`TCP` / `UDP` / `Diğer`, veya iyi bilinen port grupları) ayrı `(tau_high, tau_mid, tau_low)` eşikleri tutmak, model ağırlıklarını hiç değiştirmeden yüksek varyanslı benign protokollerdeki yanlış alarmları ciddi oranda azaltabilir.
2. **Kırmızı Katman (`tau_high`) İçin SPOT / DSPOT Kuyruk Modellemesi (Siffer et al., 2017):**
   - `Q99.9` ve `Q99.95` ampirik kuantilleri kuyrukta çok az örneğe dayandığı için oynaktır. `tau_high` için GPD tabanlı SPOT/DSPOT kullanmak, doğrudan hedeflenen risk seviyesi ($q = 10^{-4}$ gibi) üzerinden daha kararlı bir tek-akış sınırı verir.
3. **Gizli Uzay + MSE Bileşik Anomali Skoru *(DAGMM / Mahalanobis Esintili)*:**
   - Mevcut `18 → 64-32 → 8` (veya daraltılmış `k=4`) Autoencoder'ın yalnızca çıkış MSE'sine değil, `8` boyutlu gizli uzaydaki normal yoğunluğa (ör. kalibrasyon gizli vektörleri üzerinde basit bir Mahalanobis mesafesi veya küçük bir GMM) birlikte bakmak, normal trafiğin çok-modlu yapısını daha iyi ayırır.
4. **Conformal p-Değerleri ve XAI Destekli Tekrarlayan FP Analizi (Bates et al., 2023; Barbero et al., 2022):**
   - Pazartesi'deki `436` yanlış alarmın (`287` Turuncu, `73` Kırmızı, `64` Sarı) Integrated Gradients çıktıları kümelenerek hangi belirli benign servislerin/özelliklerin FP ürettiği teşhis edilebilir; gri bölgedeki düşük güvenli akışlar doğrudan kritik alarm yerine "inceleme/karantina" katmanına alınabilir.

---

## 5. Kaynakça

1. Axelsson, S. (2000). The base-rate fallacy and the difficulty of intrusion detection. *ACM Transactions on Information and System Security (TISSEC)*, 3(3), 186–205.
2. Barbero, F., Pendlebury, F., Pierazzi, F., & Cavallaro, L. (2022). Transcending TRANSCEND: Revisiting malware classification in the presence of concept drift. *Proceedings of the IEEE Symposium on Security and Privacy (S&P)*.
3. Bates, S., Candès, E., Lei, L., Romano, Y., & Sesia, M. (2023). Testing for outliers with conformal p-values. *The Annals of Statistics*, 51(1), 149–178.
4. Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. *Proceedings of the 7th SIAM International Conference on Data Mining (SDM)*, 443–448.
5. Fu, C., Li, Q., Shen, M., & Xu, K. (2021). Realtime robust malicious traffic detection via frequency domain analysis (Whisper). *Proceedings of the ACM SIGSAC Conference on Computer and Communications Security (CCS)*, 3431–3446.
6. Fu, C., Li, Q., & Xu, K. (2023). Detecting unknown encrypted malicious traffic in real time via flow interaction graph analysis (HyperVision). *Proceedings of the Network and Distributed System Security Symposium (NDSS)*.
7. Hubballi, N., & Suryanarayanan, V. (2014). False alarm minimization techniques in signature-based intrusion detection systems: A survey. *Computer Communications*, 49, 1–17.
8. Mirsky, Y., Doitshman, T., Elovici, Y., & Shabtai, A. (2018). Kitsune: An ensemble of autoencoders for online network intrusion detection. *Proceedings of the Network and Distributed System Security Symposium (NDSS)*.
9. Pietraszek, T. (2004). Using adaptive alert classification to reduce false positives in intrusion detection (ALAC). *Recent Advances in Intrusion Detection (RAID 2004)*, LNCS 3224, 102–124.
10. Ruff, L., Vandermeulen, R., Goernitz, N., Deecke, L., Siddiqui, S. A., Binder, A., Müller, E., & Kloft, M. (2018). Deep one-class classification (Deep SVDD). *Proceedings of the 35th International Conference on Machine Learning (ICML)*, 4393–4402.
11. Salah, S., Maciá-Fernández, G., & Díaz-Verdejo, J. E. (2013). A model-based survey of alert correlation techniques. *Computer Networks*, 57(5), 1289–1317.
12. Siffer, A., Fouque, P.-A., Termier, A., & Largouët, C. (2017). Anomaly detection in streams with extreme value theory (SPOT/DSPOT). *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1067–1075.
13. Sommer, R., & Paxson, V. (2010). Outside the closed world: On using machine learning for network intrusion detection. *Proceedings of the IEEE Symposium on Security and Privacy (S&P)*, 305–316.
14. Yang, L., Guo, W., Hao, Q., Ciptadi, A., Ahmadzadeh, A., Xing, X., & Wang, G. (2021). CADE: Detecting and explaining concept drift samples for security applications. *Proceedings of the 30th USENIX Security Symposium*, 2327–2344.
15. Zong, B., Song, Q., Min, M. R., Cheng, W., Lumezanu, C., Cho, D., & Chen, H. (2018). Deep autoencoding Gaussian mixture model for unsupervised anomaly detection (DAGMM). *Proceedings of the International Conference on Learning Representations (ICLR)*.
