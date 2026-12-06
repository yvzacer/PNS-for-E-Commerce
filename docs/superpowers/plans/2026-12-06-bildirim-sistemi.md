# Kişiselleştirilmiş Bildirim Sistemi — Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Hedef:** Bir müşteri kaydından churn olasılığı, fuzzy risk ve segment, kanal ve indirim kararı ve guardrail'li bir mesaj üreten, tek notebook'luk uçtan uca sistem.

**Mimari:** Tek bir Jupyter notebook, ders notebook'larıyla aynı "Part" yapısında. Model scikit-learn ile, fuzzy kısmı W08'deki fonksiyonlarla NumPy ile sıfırdan, ajan W03'teki "üret → kontrol et → düzelt" döngüsüyle kurulur. Testler notebook'un içindeki `assert` hücreleridir. Notebook baştan sona hatasız çalışıyorsa testler geçmiş demektir.

**Teknolojiler:** Python 3.11, pandas, NumPy, scikit-learn, matplotlib. LLM için isteğe bağlı olarak `anthropic` paketi.

**Tasarım belgesi:** `docs/2026-12-06-bildirim-sistemi-tasarim.md`

## Genel kısıtlar

- Tek dosya: `Personalised_Notification_System.ipynb` (proje kökünde). Notebook dili İngilizce, mesajlar da İngilizce.
- Fuzzy için hazır kütüphane kullanılmaz. `trap`, `tri`, `variable`, `fuzzify`, `centroid`, `mamdani`, `plot_variable` fonksiyonları W08'deki imzalarla ve aynı davranışla yazılır (kaynak: `../MIS443_Material/W08_Fuzzy_Logic.ipynb`).
- Renkler W08 ile aynı: `TEAL, NAVY, GREY, RED, LIGHT = "#00A5B4", "#1F3B57", "#9AA5B1", "#B03A2E", "#7FD3DA"`.
- `RANDOM_STATE = 42` her yerde kullanılır.
- Veri bölme: katmanlı olarak %70 eğitim, %15 doğrulama, %15 test. Bütün fit işlemleri ve yüzdelik hesapları yalnızca eğitim seti üzerinde yapılır.
- `City` sütunu modelden çıkarılır. Hedef değişken `Churned`. Veride ID sütunu yok, satır indeksi ID olarak kullanılır.
- API anahtarı olmadan "Run all" hatasız çalışmalıdır. Gerçek LLM yalnızca `ANTHROPIC_API_KEY` tanımlıysa kullanılır, model `claude-haiku-5-5`.
- İzinli indirim seviyeleri: {0, 5, 10, 15, 20}. Uzunluk sınırları: push 120, SMS 160, e-posta 600 karakter.
- Her Part ders formatında biter: önce "What to notice", sonra gerekiyorsa "Business interpretation" markdown hücresi.

## Gözden geçirmede dikkat edilecekler

1. **Eğitim aralığı dışındaki değerler** (örneğin test setinde eğitim setindeki maksimumu aşan LTV): Hiçbir kural tetiklenmezse centroid NaN döner. Girdiler değişkenin aralığına kırpılmalı (clip). Uç değerlerde de geçerli bir öncelik ve indirim çıkmalı.
2. **Eksik değerli satırlar** (segment ve kanal hesabında): Ham satırdaki NaN değerler eğitim medyanıyla doldurulmalı. Kanal kararında eksik değerin derecesi 0 sayılmalı. Hiçbir aşama NaN döndürmemeli.
3. **"no_send" kararı:** Bu paketler için LLM çağrılmamalı, mesaj boş kalmalı.
4. **LLM'in indirimi farklı yazması** ("15 %", "15 percent", "fifteen percent"): `check_message` rakamla yazılan yüzde ifadelerini yakalamalı.
5. **Kanal derecelerinin eşit olması** (iki derece de 0 ise): Kural gereği SMS, dereceler eşit ve 0,3 veya üstündeyse e-posta seçilmeli.

Bu maddelerin her biri aşağıdaki ilgili görevde bir `assert` olarak bulunuyor.

---

### Görev 1: Kurulum, veri ve keşifçi analiz (Part 0–1)

**Dosyalar:** Oluştur: `Personalised_Notification_System.ipynb`

**Arayüzler:**
- Üretir: `df: pd.DataFrame` (50.000×25, indeks = müşteri ID'si), `TARGET = "Churned"`, `CAT_COLS = ["Gender", "Country", "Signup_Quarter"]`, `DROP_COLS = ["City"]`, `NUM_COLS` (geri kalan 20 sayısal sütun), renk sabitleri, `RANDOM_STATE`.

- [ ] **Adım 1:** Başlık hücresi yazılır (W08 formatında: üniversite satırı, kısa özet, öğrenme hedefleri, "How to use"). Ardından import ve sabit hücreleri eklenir.
- [ ] **Adım 2:** Test hücresi yazılır:
```python
assert df.shape == (50000, 25)
assert abs(df[TARGET].mean() - 0.289) < 0.001
assert set(CAT_COLS + DROP_COLS + NUM_COLS + [TARGET]) == set(df.columns)
assert len(NUM_COLS) == 20
```
- [ ] **Adım 3:** Veri yükleme ve keşifçi analiz hücreleri yazılır: eksik değer tablosu (yüzde olarak), churn oranı, ülke dağılımı, churn=0 ve churn=1 için `Days_Since_Last_Purchase` ve `Login_Frequency` kutu grafikleri. Bölüm "What to notice" notuyla biter.
- [ ] **Adım 4:** `jupyter nbconvert --to notebook --execute --inplace Personalised_Notification_System.ipynb` çalıştırılır. Beklenen: hatasız tamamlanır.

### Görev 2: Hazırlık ve churn modeli (Part 2)

**Arayüzler:**
- Tüketir: `df`, `CAT_COLS`, `NUM_COLS`, `TARGET`.
- Üretir:
  - `X_train, X_val, X_test, y_train, y_val, y_test` (indeksler korunur)
  - `preprocess: ColumnTransformer` (sayısal sütunlar: medyan doldurma; kategorik sütunlar: en sık değerle doldurma ve `OneHotEncoder(handle_unknown="ignore")`)
  - `models: dict[str, Pipeline]`
  - `val_auc: dict[str, float]`, `best_name: str`, `best_model: Pipeline`
  - `predict_churn(X: pd.DataFrame) -> np.ndarray` (1. sınıfın olasılığı)
  - `test_prob: pd.Series` (indeksi `X_test` ile aynı)

- [ ] **Adım 1:** Test hücresi yazılır:
```python
assert len(X_train) == 35000 and len(X_val) == 7500 and len(X_test) == 7500
assert set(X_train.index).isdisjoint(X_test.index)
assert abs(y_train.mean() - y_test.mean()) < 0.01
assert val_auc[best_name] == max(val_auc.values())
assert test_prob.between(0, 1).all() and test_prob.index.equals(X_test.index)
```
- [ ] **Adım 2:** Bölme işlemi yapılır: `train_test_split` iki kez çağrılır (önce %70 / %30, sonra kalan %30 ikiye), ikisinde de `stratify` ve `RANDOM_STATE` kullanılır.
- [ ] **Adım 3:** Üç model kurulur: `LogisticRegression(max_iter=1000)` (önüne `StandardScaler` ile), `RandomForestClassifier` ve `HistGradientBoostingClassifier`. Doğrulama seti ROC-AUC değerleri `val_auc: dict[str, float]` içinde tutulur. Küçük bir hiperparametre denemesi uygulayıcıya bırakılmıştır.
- [ ] **Adım 4:** Seçilen modelin test sonuçları raporlanır: ROC-AUC, `classification_report`, karışıklık matrisi grafiği, en önemli 10 değişken (permutation importance, doğrulama seti üzerinde).
- [ ] **Adım 5:** Sızıntı kontrolü: her sayısal sütun tek başına skor olarak kullanılıp AUC hesaplanır (`max(auc, 1-auc)`). 0,95'i geçen sütun varsa markdown'da not düşülür.
- [ ] **Adım 6:** Notebook çalıştırılır (Görev 1, Adım 4'teki komut). Beklenen: hatasız tamamlanır.

### Görev 3: Fuzzy çekirdek fonksiyonları (Part 3 başı)

**Arayüzler:**
- Üretir: W08 ile aynı imzalar:
  - `trap(x, a, b, c, d)`, `tri(x, a, b, c)`
  - `variable(lo, hi, **terms) -> dict` (`"x"` ve `"terms"` anahtarları)
  - `fuzzify(var, value) -> dict[str, float]`
  - `centroid(x, mu) -> float`
  - `mamdani(inputs: dict, variables: dict, rules: list[dict], output: str) -> tuple[float, list, np.ndarray]`
  - `plot_variable(var, title, value=None, ax=None)`
  - Ek olarak: `clip_inputs(inputs: dict, variables: dict) -> dict` (her değeri `var["x"]` aralığına kırpar).

- [ ] **Adım 1:** Test hücresi yazılır. Bu testler W08'deki bahşiş örneğini yeniden üretir:
```python
assert trap(5, 0, 0, 10, 20) == 1.0 and trap(15, 0, 0, 10, 20) == 0.5
assert tri(5, 0, 5, 10) == 1.0 and tri(10, 0, 5, 10) == 0.0
_tip, _, _ = mamdani({"food": 6.5, "service": 9.8}, TIP_VARS, TIP_RULES, "tip")
assert abs(_tip - 19.9) < 0.1  # W08 çıktısı: "centroid: tip = 19.9 %"
assert clip_inputs({"food": 99}, TIP_VARS)["food"] == 10
```
  (`TIP_VARS` ve `TIP_RULES` bu test için W08'den aynen kopyalanır.)
- [ ] **Adım 2:** Fonksiyonlar W08'den uyarlanarak yazılır. `mamdani` fonksiyonu girdileri önce `clip_inputs` ile kırpar.
- [ ] **Adım 3:** Notebook çalıştırılır. Beklenen: hatasız tamamlanır.

### Görev 4: Üyelik fonksiyonları, risk seviyesi ve segment (Part 3a–3b)

**Arayüzler:**
- Tüketir: Görev 2'den `preprocess`, `X_train`, `X_test`, `test_prob`; Görev 3'ün fonksiyonları.
- Üretir:
  - `MEDIANS: dict[str, float]` (eğitim seti medyanları)
  - `PCT: pd.DataFrame` (satırlar sütun adları; kolonlar `min, P10, P25, P50, P75, P90, max`; eğitim seti, NaN'lar hariç)
  - `data_variable(col: str) -> dict`, terimleri `low, medium, high`
  - `CHURN`: churn olasılığı için `variable`
  - `fill_row(row: pd.Series) -> pd.Series` (NaN değerleri `MEDIANS` ile doldurur)
  - `risk_tier(p: float) -> tuple[str, dict]`
  - `segment_degrees(row: pd.Series) -> dict[str, float]`
  - `assign_segment(row: pd.Series) -> tuple[str, dict]`

- [ ] **Adım 1:** Test hücresi yazılır:
```python
assert risk_tier(0.05)[0] == "low" and risk_tier(0.45)[0] == "medium" and risk_tier(0.9)[0] == "high"
assert risk_tier(0.0)[0] == "low" and risk_tier(1.0)[0] == "high"
r = X_test.iloc[0].copy(); r[:] = np.nan; r[CAT_COLS] = X_test.iloc[0][CAT_COLS]
lab, deg = assign_segment(r)                       # tamamen eksik satır
assert lab in SEGMENTS and all(0 <= v <= 1 for v in deg.values())
weak = {k: 0.2 for k in SEGMENTS if k != "standard"}
assert pick_segment(weak) == "standard"            # bütün dereceler 0,3'ün altında
```
- [ ] **Adım 2:** `PCT`, `data_variable` ve `CHURN` yazılır. Değerler tasarım belgesinden alınır:
  - veri değişkenleri: `low = trap(min, min, P10, P50)`, `medium = tri(P25, P50, P75)`, `high = trap(P50, P90, max, max)`
  - churn olasılığı: `low = trap(0, 0, .20, .35)`, `medium = tri(.25, .45, .65)`, `high = trap(.55, .70, 1, 1)`
  - `PCT` tablosu markdown'da gösterilir.
- [ ] **Adım 3:** Segmentler yazılır. `SEGMENTS = ["discount_seeker", "loyal_high_value", "dormant", "dissatisfied", "standard"]`. Kurallar (AND = min, OR = max):
  - `discount_seeker` = min(Discount_Usage_Rate.high, Average_Order_Value.low)
  - `loyal_high_value` = min(Lifetime_Value.high, Login_Frequency.high)
  - `dormant` = min(Days_Since_Last_Purchase.high, Login_Frequency.low)
  - `dissatisfied` = max(Customer_Service_Calls.high, Returns_Rate.high)
  - `pick_segment(deg)`: en yüksek derece 0,3'ün altındaysa `"standard"`, değilse argmax.
- [ ] **Adım 4:** Grafikler eklenir: risk ve segmentlerde kullanılan değişkenlerin üyelik fonksiyonları (`plot_variable`), test setinde segment ve risk dağılımları (çubuk grafik).
- [ ] **Adım 5:** Notebook çalıştırılır. Beklenen: hatasız tamamlanır.

### Görev 5: İki aşamalı Mamdani ve karşılaştırma (Part 3c–3e)

**Arayüzler:**
- Tüketir: `CHURN`, `data_variable`, `mamdani`.
- Üretir:
  - `PRIORITY` (0–100): `low = trap(0, 0, 20, 40)`, `medium = tri(30, 50, 70)`, `high = trap(60, 80, 100, 100)`
  - `DISCOUNT` (0–20): `none = trap(0, 0, 2, 6)`, `small = tri(4, 9, 14)`, `large = trap(12, 17, 20, 20)`
  - `priority(p: float, ltv: float) -> float`, `priority_label(prio: float) -> str`
  - `discount(prio: float, disc_usage: float) -> int` (izinli seviyelere yuvarlanmış)
  - `crisp_discount(p: float, ltv: float, disc_usage: float) -> int`

  Çıktı fonksiyonlarının sınırları tasarım belgesinde yoktu, bu plan için ben seçtim.

- [ ] **Adım 1:** Test hücresi yazılır:
```python
lo_ltv, hi_ltv = PCT.loc["Lifetime_Value", "P10"], PCT.loc["Lifetime_Value", "P90"]
hi_du = PCT.loc["Discount_Usage_Rate", "P90"]
assert priority(0.05, lo_ltv) < priority(0.9, hi_ltv)
assert discount(priority(0.05, lo_ltv), hi_du) == 0             # low priority → none
assert discount(priority(0.95, hi_ltv), hi_du) >= 15            # high + high → large
assert discount(priority(0.9, 1e9), 1e9) in {0, 5, 10, 15, 20}  # aralık dışı → kırpılır, NaN olmaz
probs = np.linspace(0, 1, 101)
d = [discount(priority(p, PCT.loc["Lifetime_Value", "P50"]), hi_du) for p in probs]
assert all(a <= b for a, b in zip(d, d[1:]))                    # olasılık arttıkça indirim azalmaz
```
- [ ] **Adım 2:** FIS-1 ve FIS-2 kuralları, tasarım belgesindeki 3×3 tablolardan W08'deki `TABLE → RULES` kalıbıyla oluşturulur. `discount` fonksiyonu centroid değerini `{0, 5, 10, 15, 20}` içindeki en yakın seviyeye yuvarlar.
- [ ] **Adım 3:** Keskin karşılaştırma fonksiyonu `crisp_discount` yazılır. Eşikler: churn > 0,5 ve LTV > P50 ise 15; churn > 0,5 ise 10; diğer durumlarda 0. Grafikler:
  - Dersteki 4.1 bölümü gibi: LTV = P50 ve indirim eğilimi = P90 sabitken churn olasılığı 0'dan 1'e değişir, keskin ve fuzzy indirim aynı grafikte çizilir.
  - Churn × LTV → öncelik kontur grafiği.
  - Tek bir örnek müşteri için W08 tarzında dört panelli Mamdani adımları grafiği.
- [ ] **Adım 4:** Notebook çalıştırılır. Beklenen: hatasız tamamlanır.

### Görev 6: Kanal ve karar paketi (Part 4)

**Arayüzler:**
- Tüketir: Görev 4 ve 5'in fonksiyonları, `test_prob`.
- Üretir:
  - `choose_channel(raw_row: pd.Series) -> str` ("email", "push" veya "sms")
  - `message_type(risk: str, prio_label: str, disc: int) -> str` ("offer", "thanks" veya "no_send")
  - `build_package(cid: int) -> dict`. Anahtarlar: `customer_id, churn_prob, risk, risk_degrees, segment, segment_degrees, priority, max_discount, channel, message_type, facts` (`facts`: `list[str]`, 2–3 madde)

- [ ] **Adım 1:** Test hücresi yazılır:
```python
row = X_test.iloc[0].copy()
row["Email_Open_Rate"] = np.nan; row["Mobile_App_Usage"] = np.nan
assert choose_channel(row) == "sms"                      # iki derece de 0 → sms
assert channel_from_degrees(0.8, 0.8) == "email" and channel_from_degrees(0.2, 0.1) == "sms"
assert message_type("low", "low", 0) == "no_send" and message_type("high", "high", 15) == "offer"
assert message_type("medium", "medium", 0) == "thanks"
pkg = build_package(X_test.index[0])
assert set(pkg) == {"customer_id","churn_prob","risk","risk_degrees","segment","segment_degrees",
                    "priority","max_discount","channel","message_type","facts"}
assert all(pd.notna(v) for v in [pkg["churn_prob"], pkg["priority"], pkg["max_discount"]])
```
- [ ] **Adım 2:** `channel_from_degrees(email_deg: float, push_deg: float) -> str` ve `choose_channel` yazılır. `choose_channel`, ham satırda NaN olan kanalın derecesini 0 sayar, diğer değerleri `data_variable(...)["terms"]["high"]` ile hesaplar.
- [ ] **Adım 3:** `message_type` ve `build_package` yazılır. `build_package` segment için `fill_row` kullanır, kanal için ham satırı kullanır. `facts` örneği: "71 days since last purchase".
- [ ] **Adım 4:** Notebook çalıştırılır. Beklenen: hatasız tamamlanır.

### Görev 7: Mesaj ajanı (Part 5)

**Arayüzler:**
- Tüketir: `build_package`'in ürettiği `dict`.
- Üretir:
  - `LENGTH_LIMIT = {"push": 120, "sms": 160, "email": 600}`, `FORBIDDEN: list[str]` (en az "guaranteed" ve "free forever")
  - `mock_llm(package: dict, feedback: str | None = None) -> str`
  - `real_llm(package: dict, feedback: str | None = None) -> str` (yalnızca anahtar varsa kullanılır)
  - `check_message(msg: str, package: dict) -> list[str]` (hata listesi; boş liste = geçti)
  - `write_message(package: dict, llm=None) -> dict`. Anahtarlar: `message, source ("llm" | "mock" | "fallback" | "none"), attempts: int, errors: list[str]`

- [ ] **Adım 1:** Test hücresi yazılır:
```python
p = {**pkg, "max_discount": 10, "channel": "sms", "message_type": "offer"}
assert check_message("Get 15% off today!", p)                 # izin verilenden yüksek indirim
assert check_message("Get 15 % off", p) and check_message("15 percent off", p)
assert not check_message("Get 10% off your next order.", p)
assert check_message("x" * 161, p)                            # SMS uzunluk sınırı aşıldı
assert check_message("Guaranteed 5% off", p)                  # yasak ifade
assert check_message("5% off", {**p, "max_discount": 0, "message_type": "thanks"})
bad = lambda pkg, feedback=None: "Get 50% off, guaranteed!"
out = write_message(p, llm=bad)
assert out["source"] == "fallback" and out["attempts"] == 2 and not check_message(out["message"], p)
assert write_message({**p, "message_type": "no_send"})["source"] == "none"
for k in ["offer", "thanks"]:
    for ch in LENGTH_LIMIT:
        q = {**p, "message_type": k, "channel": ch}
        assert not check_message(mock_llm(q), q)               # şablonlar kendi kontrolünden geçer
```
- [ ] **Adım 2:** `check_message` yazılır. Yüzde bulma ifadesi: `r"(\d+(?:\.\d+)?)\s*(?:%|percent)"` (büyük/küçük harf duyarsız). İndirim 0 ise mesajda hiçbir yüzde geçmemeli.
- [ ] **Adım 3:** `mock_llm` (segment × mesaj türü şablonları, metinleri uygulayıcıya bırakıldı) ve `real_llm` yazılır. `real_llm` için sistem talimatı, tasarım belgesindeki dört kuralı içerir. Karar paketi JSON olarak gönderilir, `feedback` varsa mesaja eklenir. `max_tokens` 300.
- [ ] **Adım 4:** `write_message` yazılır:
  - `message_type == "no_send"` ise LLM çağrılmadan `source="none"` döndürülür.
  - `llm` verilmemişse anahtar varsa `real_llm`, yoksa `mock_llm` kullanılır.
  - Üretilen mesaj kontrol edilir. Hata varsa hatalar `feedback` olarak verilip bir kez daha üretilir.
  - İkinci deneme de başarısız olursa `mock_llm` mesajı `source="fallback"` olarak döndürülür.
- [ ] **Adım 5:** Notebook çalıştırılır (anahtar tanımlı değilken). Beklenen: hatasız tamamlanır.

### Görev 8: Uçtan uca demo, değerlendirme ve yorum (Part 6–7)

**Arayüzler:**
- Tüketir: önceki tüm görevlerin çıktıları.
- Üretir:
  - `notify(cid: int) -> dict` (paketin tamamı ve `write_message` sonucu, tek satırlık sözlük)
  - `demo: pd.DataFrame` (20 satır)
  - `cost_table: pd.DataFrame`

- [ ] **Adım 1:** Test hücresi yazılır:
```python
assert len(demo) == 20 and demo["risk"].nunique() == 3
assert demo["segment"].nunique() >= 3
assert (demo["source"] != "none").sum() == (demo["message_type"] != "no_send").sum()
sent = demo[demo["source"].isin(["llm", "mock", "fallback"])]
assert all(not check_message(m, build_package(c)) for m, c in zip(sent["message"], sent["customer_id"]))
assert set(cost_table.index) == {"blanket_15", "fuzzy"}
```
- [ ] **Adım 2:** `notify` yazılır. 20 müşteri seçilir: test setinde risk × segment grupları oluşturulur, her gruptan sırayla birer müşteri `RANDOM_STATE` ile seçilir, 20'ye ulaşınca durulur. `demo` tablosu gösterilir.
- [ ] **Adım 3:** Değerlendirme yapılır:
  - Guardrail sonuçları: geçen mesaj sayısı, yeniden üretilen mesaj sayısı (attempts == 2), fallback sayısı.
  - `cost_table`: test setinin tamamında iki satır. Kolonlar:
    - `customers_targeted`
    - `total_discount_cost` (= Σ indirim% × `Average_Order_Value`, varsayım olarak markdown'da yazılır)
    - `share_to_churners` (indirim alan müşteriler içinde gerçekten churn edenlerin oranı)
    - `churners_reached` (churn eden müşterilerin ne kadarının indirim aldığı)
- [ ] **Adım 4:** Part 7 markdown hücresi yazılır: iş açısından yorum ve sınırlamalar (tasarım belgesindeki üç madde), ayrıca W08 tarzında "Try it yourself" bölümü (2–3 madde).
- [ ] **Adım 5:** Son doğrulama: `ANTHROPIC_API_KEY` tanımlı değilken notebook çalıştırılır (Görev 1, Adım 4'teki komut). Beklenen: hatasız tamamlanır. Anahtar varsa bir kez de anahtarla çalıştırılır ve `demo` tablosunda `source == "llm"` olan satırlar görülmelidir.
