# Kişiselleştirilmiş Bildirim Sistemi — Tasarım Belgesi

**Ders:** MIS443 Applied AI in Business · **Öğrenci:** Yavuz Acer · **Teslim:** 15 Aralık 2026
**Durum:** Taslak, onay bekliyor · **Tarih:** 6 Aralık 2026

> İşaretler: **[karar]** = konuşmada birlikte kararlaştırıldı. **[öneri]** = benim önerim, değiştirilebilir.

---

## 1. Amaç ve neden

E-ticaret şirketleri müşteri davranışını kaydediyor ama kampanya bildirimlerini herkese aynı biçimde gönderiyor. Bu proje, bir müşteri kaydını alıp şunları üreten uçtan uca bir sistem kuruyor:

**churn olasılığı → risk seviyesi ve segment → kanal ve indirim kararı → gönderilmeye hazır mesaj**

Projenin ders için önemi: üç farklı yapay zekâ yöntemi (denetimli öğrenme, fuzzy logic, LLM ajanı) gerçek bir iş kararında birlikte kullanılıyor. Bulanık mantık (8. hafta) ve guardrail'li ajan (3. hafta) yapıları ders notebook'larıyla aynı tarzda kuruluyor. Ara rapor (midterm) ile tutarlı.

## 2. Hedefler, kapsam dışı olanlar, kaçınılacaklar

**Hedefler**
- 50.000 müşterilik veriyle eğitilmiş, test setinde raporlanan bir churn modeli.
- Risk seviyesi ve segmentin fuzzy üyelik dereceleriyle belirlenmesi.
- İki aşamalı Mamdani sistemiyle müdahale önceliği ve indirim oranının hesaplanması.
- Kurallara bağlı kalan bir mesaj ajanı. Test setinden 20 örnek müşteri için mesaj üretilmesi.
- Hepsinin tek bir notebook'ta, "Run all" ile ve API anahtarı olmadan çalışması.

**Kapsam dışı**
- Arayüz (Streamlit vb.). **[karar]**
- Gerçekten bildirim göndermek.
- Kanal veya teklife verilen yanıtı modelle öğrenmek (veride bu bilgi yok).
- Kümeleme ve A/B testi.

**Kaçınılacaklar** (teknik olarak çalışsa bile proje başarısız sayılır)
- İndirim kararını LLM'in vermesi. Kararı fuzzy sistemi verir, LLM sadece metni yazar.
- Notebook'un API anahtarı olmadan çalışmaması.
- Üyelik fonksiyonu sınırlarının gerekçesiz, elle seçilmiş sayılar olması.
- Veri sızıntısı: eksik değer doldurma veya ölçekleme işlemlerinin tüm veri üzerinde fit edilmesi.

## 3. Kısıtlar

- Teslime 9 gün var (15 Aralık).
- Python, Colab/Jupyter. Kütüphaneler: NumPy, pandas, scikit-learn, matplotlib. Fuzzy için hazır kütüphane kullanılmaz, derstekiyle aynı biçimde NumPy ile sıfırdan yazılır. **[karar]**
- Veri:
  - `ecommerce_customer_churn_dataset.csv`: 50.000 satır, 25 sütun.
  - Hedef değişken `Churned` (oranı %28,9).
  - 14 sütunda eksik değer var. En fazla eksik: sosyal medya skoru %12, kredi bakiyesi %11, mobil uygulama kullanımı %10.

## 4. Yaklaşımlar

| Yaklaşım | Artısı | Eksisi |
|---|---|---|
| **A) Tek notebook, LLM için gerçek model + MockLLM yedeği** | 9 güne sığar, değerlendirilmesi kolay, anahtarsız çalışır | Görsel bir arayüz yok |
| B) Notebook + Streamlit demo | Sunumda etkileyici durur | 1–2 gün daha alır, ayrıca çalıştırmak gerekir |
| C) `.py` modülleri + notebook | Yazılım açısından daha düzenli | Ders için gereksiz, adımlar notebook'ta görünmez |

**Seçilen: A. [karar]** Arayüz istenmedi, notebook'ta çalışması yeterli.

## 5. Notebook yapısı

Ders notebook'larıyla aynı biçim: başlık, öğrenme hedefleri, "Part" bölümleri, her bölümün sonunda "What to notice" ve "Business interpretation" notları. Rapor İngilizce olduğu için notebook da İngilizce yazılır. **[öneri]**

0. Kurulum: importlar, sabitler, `random_state=42`
1. Veri ve keşifçi analiz
2. Hazırlık ve churn modeli
3. Fuzzy logic: risk, segment, iki aşamalı Mamdani
4. Kanal kararı ve karar paketi
5. Mesaj ajanı (LLM ve guardrail)
6. Uçtan uca demo ve değerlendirme
7. İş açısından yorum ve sınırlamalar

## 6. Bölüm detayları

### Part 1 — Veri ve keşifçi analiz
- Eksik değer tablosu, churn oranı, ülke dağılımı.
- Churn eden ve etmeyen müşterilerde temel değişkenlerin karşılaştırılması (örneğin `Days_Since_Last_Purchase`, `Login_Frequency`).

### Part 2 — Hazırlık ve model
- **Bölme:** Katmanlı (stratified) olarak %70 eğitim, %15 doğrulama, %15 test. **[öneri]**
- **Eksik değerler:** Sayısal sütunlara medyan, kategorik sütunlara en sık değer atanır. Doldurma kuralları yalnızca eğitim seti üzerinde öğrenilir (fit). Bu adım sklearn `Pipeline` içinde yapılır.
- **Kategorik sütunlar:** `Gender`, `Country` ve `Signup_Quarter` one-hot olarak kodlanır. `City` modelden çıkarılır, çünkü `Country`'nin bir alt kırılımı ve çok sayıda kategori ekliyor. **[öneri]**
- **Modeller:**
  - Lojistik regresyon (referans model)
  - Random Forest
  - `HistGradientBoostingClassifier` (ek kurulum gerektirmez)
- **Model seçimi:** Doğrulama setindeki ROC-AUC'ye göre.
- **Test raporu:** ROC-AUC, precision, recall, F1, karışıklık matrisi ve en önemli değişkenler.
- **Sızıntı kontrolü:** Herhangi bir tek değişken tek başına AUC > 0,95 veriyorsa bu değişken incelenir ve raporda belirtilir.
- **Çıktı:** Test setindeki her müşteri için `churn_prob`.

### Part 3 — Fuzzy logic
Dersteki fonksiyonlarla aynı arayüz kullanılır: `trap`, `tri`, `variable`, `fuzzify`, `mamdani`, `centroid`, `plot_variable`. **[karar]**

**Üyelik fonksiyonu sınırları.** Veri değişkenlerinde sınırlar eğitim setinin P10, P25, P50, P75 ve P90 yüzdeliklerinden alınır:
- *düşük* = trap(min, min, P10, P50)
- *orta* = tri(P25, P50, P75)
- *yüksek* = trap(P50, P90, max, max)

Bu yüzdelik değerleri raporda tablo olarak verilir. **[öneri]**

**Churn olasılığı (0–1).** Model çıktısı olduğu için sabit sınırlar kullanılır. Gerekçe, temel churn oranının 0,29 olması:
- düşük = trap(0, 0, 0,20, 0,35)
- orta = tri(0,25, 0,45, 0,65)
- yüksek = trap(0,55, 0,70, 1, 1)

**[öneri]**

**3a. Risk seviyesi.** Churn olasılığı bulanıklaştırılır. Etiket, üyelik derecesi en yüksek olan terimdir. Dereceler de karar paketine eklenir.

**3b. Segment** (Mamdani gerekmez, sadece üyelik ve operatörler):

| Segment | Kural |
|---|---|
| İndirim avcısı | `Discount_Usage_Rate` YÜKSEK **AND** `Average_Order_Value` DÜŞÜK |
| Sadık yüksek değerli | `Lifetime_Value` YÜKSEK **AND** `Login_Frequency` YÜKSEK |
| Uykuya dalan | `Days_Since_Last_Purchase` YÜKSEK **AND** `Login_Frequency` DÜŞÜK |
| Memnuniyetsiz | `Customer_Service_Calls` YÜKSEK **OR** `Returns_Rate` YÜKSEK |
| Standart | En yüksek segment derecesi 0,3'ün altındaysa |

Müşteriye en yüksek dereceli segment atanır. **[öneri]** Bu adımdaki eksik değerler Part 2'deki doldurma kuralıyla doldurulur.

**3c. FIS-1: Müdahale önceliği (0–100).** Girdiler: churn olasılığı ve `Lifetime_Value`. Çıktı terimleri: low, medium, high.

| Churn \ Değer | düşük | orta | yüksek |
|---|---|---|---|
| **düşük** | low | low | medium |
| **orta** | low | medium | high |
| **yüksek** | medium | high | high |

**3d. FIS-2: İndirim oranı (%0–20).** Girdiler: öncelik (FIS-1 çıktısı) ve `Discount_Usage_Rate`. Çıktı terimleri: none, small, large.

| Öncelik \ İndirim eğilimi | düşük | orta | yüksek |
|---|---|---|---|
| **low** | none | none | none |
| **medium** | none | small | small |
| **high** | small | small | large |

Centroid ile bulunan değer en yakın izinli seviyeye yuvarlanır: {0, 5, 10, 15, 20}. **[öneri]** Bu değer ajanın verebileceği **maksimum indirimdir** (guardrail).

Kural tabloları **[öneri]**. Hepsi bir iş yöneticisinin okuyabileceği cümleler ve dersteki 3×3 tablo biçiminde.

**3e. Keskin ve bulanık karşılaştırması.** Dersteki 4.1 bölümündeki gibi: değer orta seviyedeyken churn olasılığı 0'dan 1'e değiştirilir ve keskin eşikli indirim ile fuzzy indirim aynı grafikte çizilir. Ayrıca derstekine benzer bir kontur grafiği çizilir: churn × değer → öncelik.

### Part 4 — Kanal ve karar paketi
**Kanal seçimi.** Üç kanal var: e-posta, push bildirimi ve SMS.
- `Email_Open_Rate` ve `Mobile_App_Usage` için "yüksek" üyelik derecesi hesaplanır. Derecesi daha yüksek olan kanal seçilir (e-posta veya push).
- İki derece de 0,3'ün altındaysa SMS seçilir, yani müşteri iki kanala da ilgisiz demektir.
- Eksik değerin derecesi 0 kabul edilir. Dereceler eşitse e-posta seçilir. **[öneri]**

Veride doğrudan kanal yanıtı bilgisi olmadığı için `Social_Media_Engagement_Score` kanal kararında kullanılmaz.

**Mesaj türü:**
- İndirim 0 ise → teşekkür veya hatırlatma mesajı.
- İndirim 0'dan büyükse → teklif mesajı.
- Risk düşük ve öncelik low ise → mesaj gönderilmez ("no-send"). Bu da gereksiz bildirimden kaçınmak demek.

**Karar paketi** (sözlük yapısı):
- müşteri id'si (veride ID sütunu yok, satır indeksi kullanılır), churn olasılığı, risk seviyesi ve dereceleri
- segment ve dereceleri, öncelik
- maksimum indirim, kanal, mesaj türü
- müşteriye dair 2–3 olgu (örneğin "son alışverişten bu yana 71 gün")

### Part 5 — Mesaj ajanı
W03'teki yapı: hedef → üret → kontrol et → gerekirse düzelt.

- **`write_message(package)`** iki modda çalışır:
  - **Gerçek LLM:** Ortam değişkeninde API anahtarı varsa. Varsayılan model Claude Haiku (`claude-haiku-5-5`). Fonksiyon sağlayıcıdan bağımsız yazılır, istenirse başka bir LLM'e geçmek tek fonksiyonu değiştirmekle olur. **[öneri]** (Derste 11. haftada belirli bir LLM kullanılacaksa o seçilir.)
  - **MockLLM:** Anahtar yoksa segment, mesaj türü ve kanala göre doldurulan şablonlarla çalışır. Deterministiktir, notebook her zaman çalışır.
- **Prompt:** Sistem talimatı ve karar paketi. Kurallar: yalnızca paketteki indirimi kullan, kanal uzunluk sınırına uy, yanlış veya abartılı vaatte bulunma, müşterinin kişisel verisini mesaja yazma.
- **Guardrail kontrolü `check_message(msg, package)`:**
  - Mesajda geçen yüzde, maksimum indirimden büyük olmamalı.
  - Uzunluk sınırı: push ≤ 120, SMS ≤ 160, e-posta ≤ 600 karakter.
  - Yasak ifadeler listesinde bir ifade geçmemeli (örneğin "guaranteed", "free forever").
  - İndirim 0 iken mesajda indirim olmamalı.
- **Döngü:** Kontrol başarısız olursa hata açıklamasıyla bir kez yeniden üretilir. Yine başarısız olursa MockLLM şablonu kullanılır ve durum log'a "fallback" olarak yazılır.
- **Dil:** Mesajlar İngilizce. **[öneri]**

### Part 6 — Uçtan uca demo ve değerlendirme
- `notify(customer_row)` fonksiyonu tek bir müşteri için tüm hattı çalıştırır ve sonucu bir tablo satırı olarak döndürür.
- Test setinden 20 müşteri seçilir: her risk seviyesinden ve segmentten örnek olacak şekilde, `random_state` sabit.
- **Değerlendirme:**
  1. Model metrikleri (Part 2).
  2. Segment ve risk seviyesi dağılımları.
  3. 20 mesaj için guardrail kontrolünden geçme oranı, yeniden üretme ve fallback sayıları.
  4. **Basit iş hesabı:** Herkese %15 indirim gönderen toplu kampanya ile fuzzy hedefleme karşılaştırılır. Test setinde toplam indirim maliyeti ve indirimin churn eden müşterilere ulaşma oranı (recall'a benzer) hesaplanır. Varsayımlar açıkça yazılır. **[öneri]**

### Part 7 — İş açısından yorum ve sınırlamalar
- Kanal ve teklif kararları kural tabanlıdır, veriden öğrenilmemiştir. Gerçek kullanımda A/B testiyle ayarlanmalıdır.
- Üyelik fonksiyonları ve kural tabloları uzman bilgisine dayanır.
- LLM maliyeti ve riski, guardrail sayesinde nasıl kontrol altında tutuluyor.

## 7. Zaman planı

| Gün | İş |
|---|---|
| 6–7 Ara | Part 1 ve Part 2'deki hazırlık |
| 8–9 Ara | Part 2: modeller ve değerlendirme |
| 10 Ara | Part 3: fuzzy |
| 11 Ara | Part 4 ve Part 5 |
| 12 Ara | Part 6 ve Part 7 |
| 13–14 Ara | Final raporu, düzeltmeler |
| 15 Ara | Teslim (yedek gün) |

## 8. Uygulayıcıya bırakılanlar
- Hiperparametreler: küçük bir arama yeterli, örneğin RF için `n_estimators` ve `max_depth`.
- Grafiklerin renkleri: dersteki `TEAL`/`NAVY` paletiyle uyumlu olmalı.
- MockLLM şablonlarının tam metinleri.
- Yasak ifadeler listesinin içeriği.
