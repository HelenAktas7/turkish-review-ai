# Turkish Review AI

Türkçe e-ticaret müşteri yorumlarını birbirinden bağımsız **3 boyutta** analiz eden uçtan uca Doğal Dil İşleme (NLP), **FastAPI REST API** ve **Web Arayüzü** projesi:

1. **Duygu Analizi (`sentiment`):** `OLUMLU`, `KARIŞIK / OLUMSUZ EĞİLİMLİ` ve `OLUMSUZ` + tahmini destekleyen anahtar kelimeler.
2. **Konu Sınıflandırma (`topic`):** `fiyat_deger`, `kargo_teslimat`, `satici_iade_garanti`, `urun_deneyimi` + 4 konunun olasılık dağılımı ve güçlü ikincil konu uyarısı.
3. **Aciliyet Tespiti (`urgency`):** `YOK (RUTİN)`, `DÜŞÜK (İZLEME)`, `MÜDAHALE GEREKLİ (ORTA / YÜKSEK)` + güvenlik riski sinyali kontrolü.

> Duygu, konu ve aciliyet kasıtlı olarak birbirinden bağımsız modellenmiştir. Örneğin genel olarak *olumlu* bir yorumda geçen elektrik çarpması/ısınma gibi ciddi bir sorun *yüksek aciliyet* olarak yakalanabilir. Detaylı kurallar için [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md) dosyasına bakın.

---

## Model Mimarisi ve Test Sonuçları

| Görev | Model Mimarisi | Eğitim Verisi | Bağımsız Test Sonucu | Kayıtlı Dosya |
| :--- | :--- | :--- | :--- | :--- |
| **Duygu** | Kelime (1–2) + Karakter (`char_wb` 3–5) TF-IDF + Logistic Regression (`balanced`) | 163.401 temizlenmiş yorum | Karar bantları: `<0.50` olumlu, `0.50–0.75` karışık, `>=0.75` olumsuz | [`models/sentiment_model.joblib`](models/sentiment_model.joblib) |
| **Konu (4 sınıf)** | Hibrit: `intfloat/multilingual-e5-small` + Kelime/Karakter TF-IDF + Logistic Regression | 222 yorum (147 insan + 75 AI önerisi) | **0.735 Macro F1**, **%77.8 Top-1**, **%92.6 Top-2** *(27 insan doğrulamalı test)* | [`models/topic_model.joblib`](models/topic_model.joblib) |
| **Aciliyet (2 sınıf)** | Hibrit: `intfloat/multilingual-e5-small` + Kelime/Karakter TF-IDF + Logistic Regression | 225 yorum (150 insan + 75 AI önerisi) | **0.707 Macro F1**, **%85.2 doğruluk** *(27 insan doğrulamalı test)* | [`models/urgency_model.joblib`](models/urgency_model.joblib) |

- [`data/annotations/all_annotated_reviews.csv`](data/annotations/all_annotated_reviews.csv) içinde toplam **257 etiketli yorum** bulunur (**182 insan doğrulamalı**, **75 onay bekleyen asistan önerisi**).
- Doğrulama ve test kümeleri **yalnızca bağımsız insan doğrulamalı** yorumlardan oluşur; doğrulanmamış asistan önerileri yalnızca eğitimde kullanılır.

---

## FastAPI Servisi ve Web Arayüzü

FastAPI sunucusu açılırken 3 modeli ve E5 embedding modelini `lifespan` ile belleğe **yalnızca 1 kez** yükler; aynı porttan hem REST API hem de modern web arayüzünü sunar.

| Uç Nokta | Yöntem | Açıklama |
| :--- | :---: | :--- |
| `/` | `GET` | Tek yorum ve toplu yorum analiz web arayüzü (`web/index.html`) |
| `/docs` | `GET` | Otomatik etkileşimli Swagger API dokümantasyonu |
| `/health` | `GET` | Servis ve model yüklenme sağlık kontrolü |
| `/analyze` | `POST` | Tek bir Türkçe yorumu 3 boyutta analiz eder |
| `/analyze/batch` | `POST` | En fazla 50 yorumu tek istekte toplu analiz eder |

**Örnek `POST /analyze` isteği:**

```json
{
  "text": "Kargo 5 gün geç geldi, kutu ezikti ama satıcı hemen ilgilenip yenisini yolladı."
}
```

---

## Kurulum

Python 3.12 ile Windows PowerShell'de:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(NVIDIA GPU yoksa önce CPU-only `torch` kurmak indirme boyutunu ~2.5 GB yerine ~130 MB'a düşürür. İlk çalıştırmada `intfloat/multilingual-e5-small` modeli bir defalığına Hugging Face önbelleğine indirilir.)*

---

## Temel Komutlar

```powershell
# 1) FastAPI + Web Arayüzünü başlat (http://127.0.0.1:8000 ve /docs)
.\.venv\Scripts\python.exe -m uvicorn src.api:app --reload

# 2) Terminalden etkileşimli duygu + konu + aciliyet analizi
.\.venv\Scripts\python.exe .\src\analyze_review.py

# 3) Terminalden tek bir yorumu doğrudan analiz etme
.\.venv\Scripts\python.exe .\src\analyze_review.py "Kargo çok geç geldi ve kutu hasarlıydı."

# 4) Etiket kalitesi ve dağılım kontrolleri
.\.venv\Scripts\python.exe .\src\check_annotations.py
.\.venv\Scripts\python.exe .\src\analyze_annotation_distribution.py

# 5) Onay bekleyen AI etiketlerini terminalde tek tuşla doğrulama
.\.venv\Scripts\python.exe .\src\review_labels.py --status
.\.venv\Scripts\python.exe .\src\review_labels.py --limit 30
```

---

## Proje Yapısı

```text
turkish-review-ai/
├── data/
│   └── annotations/          # İnsan doğrulamalı konu/aciliyet etiketleri ve provenance kayıtları
├── docs/
│   ├── annotation_guidelines.md
│   └── dataset_attribution.md
├── models/
│   ├── sentiment_model.joblib
│   ├── topic_model.joblib
│   └── urgency_model.joblib
├── src/
│   ├── api.py                # FastAPI servisi (/health, /analyze, /analyze/batch, /)
│   ├── analyze_review.py     # Birleşik 3 boyutlu analiz motoru (CLI + API ortak sınıf)
│   ├── review_labels.py      # Terminalde tek tuşla hızlı etiket doğrulama aracı
│   ├── save_model.py         # Duygu modeli eğitimi ve kaydı
│   ├── save_topic_model.py   # Konu modeli final testi ve kaydı
│   ├── save_urgency_model.py # Aciliyet modeli final testi ve kaydı
│   └── ...                   # Veri temizleme, bölme ve model karşılaştırma betikleri
├── web/
│   ├── index.html            # Tek ve toplu analiz web arayüzü
│   ├── styles.css
│   └── app.js
├── requirements.txt
└── README.md
```

---

## Veri Kaynağı ve Lisans

Duygu verisi, [fthbrmnby/turkish_product_reviews](https://huggingface.co/datasets/fthbrmnby/turkish_product_reviews) veri kümesinden alınmıştır. Veri kümesi kartında lisans **CC BY-SA 4.0** olarak belirtilmiştir. Bu projedeki etiketli yorumlar, kaynak yorumların üzerine konu ve aciliyet açıklamaları eklenerek oluşturulmuş türev veridir ve aynı lisans koşullarıyla paylaşılmalıdır. Atıf ve değişiklik bilgileri [`docs/dataset_attribution.md`](docs/dataset_attribution.md) dosyasındadır.
