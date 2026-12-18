# Turkish Review AI

Türkçe müşteri yorumlarını **duygu**, **konu** ve **aciliyet** olmak üzere birbirinden bağımsız 3 boyutta analiz eden makine öğrenmesi projesi.

## Proje durumu

- **Duygu modeli ([`models/sentiment_model.joblib`](models/sentiment_model.joblib)):** 235.165 yorumluk kaynak veri kümesinden temizlenmiş eğitim verisiyle **kelime (1–2 n-gram) + karakter (`char_wb` 3–5 n-gram) TF-IDF + Logistic Regression** modeli eğitildi. Karar bantları: `< 0.50` olumlu, `0.50–0.75` karışık / olumsuz eğilimli, `>= 0.75` olumsuz.
- **Konu modeli ([`models/topic_model.joblib`](models/topic_model.joblib)):** 4 operasyonel konu (`fiyat_deger`, `kargo_teslimat`, `satici_iade_garanti`, `urun_deneyimi`) için **Hibrit (`intfloat/multilingual-e5-small` embedding + kelime/karakter TF-IDF) + Logistic Regression** modeli eğitildi. Bağımsız 27 insan doğrulamalı test yorumunda **0.735 Macro F1**, **%77.8 Top-1** ve **%92.6 Top-2** doğruluk elde etti.
- **Aciliyet modeli ([`models/urgency_model.joblib`](models/urgency_model.joblib)):** `rutin` (`yok`/`dusuk`) vs `mudahale_gerekli` (`orta`/`yuksek`) ikili sınıflandırması için aynı hibrit mimariyle eğitildi. Bağımsız 27 insan doğrulamalı test yorumunda **0.707 Macro F1** ve **%85.2 doğruluk** elde etti.
- **Etiketli veri ([`data/annotations/all_annotated_reviews.csv`](data/annotations/all_annotated_reviews.csv)):** Toplam 257 yorumun **182'si insan doğrulamalı**, **75'i onay bekleyen asistan önerisidir**. Doğrulama ve test kümeleri yalnızca insan doğrulamalı yorumlardan oluşur.

Etiket tanımları ve karar kuralları için [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md) dosyasına bakın.

## Veri kaynağı ve lisans

Duygu verisi, [fthbrmnby/turkish_product_reviews](https://huggingface.co/datasets/fthbrmnby/turkish_product_reviews) veri kümesinden alınmıştır. Veri kümesi kartında lisans **CC BY-SA 4.0** olarak belirtilmiştir. Bu projedeki etiketli yorumlar, kaynak yorumların üzerine konu ve aciliyet açıklamaları eklenerek oluşturulmuş türev veridir ve aynı lisans koşullarıyla paylaşılmalıdır. Atıf ve değişiklik bilgileri [`docs/dataset_attribution.md`](docs/dataset_attribution.md) dosyasındadır.

## Kurulum

Python 3.12 ile PowerShell'de:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(NVIDIA GPU yoksa önce CPU-only `torch` kurmak indirme boyutunu ~2.5 GB yerine ~130 MB'a düşürür.)*

## Temel komutlar

```powershell
# Tek komutta duygu + konu + aciliyet analizi (etkileşimli mod)
.\.venv\Scripts\python.exe .\src\analyze_review.py

# Tek bir yorumu doğrudan analiz etme
.\.venv\Scripts\python.exe .\src\analyze_review.py "Kargo çok geç geldi ve kutu hasarlıydı."

# Etiket kalitesi ve dağılım kontrolleri
.\.venv\Scripts\python.exe .\src\check_annotations.py
.\.venv\Scripts\python.exe .\src\analyze_annotation_distribution.py

# Onay bekleyen AI etiketlerini terminalde tek tuşla doğrulama
.\.venv\Scripts\python.exe .\src\review_labels.py --status
.\.venv\Scripts\python.exe .\src\review_labels.py --limit 30
```
