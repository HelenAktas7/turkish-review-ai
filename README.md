# Turkish Review AI

Türkçe müşteri yorumlarını duygu, konu ve aciliyet açısından analiz etmek için geliştirilen makine öğrenmesi projesi.

## Proje durumu

- Kaynak veri kümesindeki 235.165 yorumla duygu analizi için TF-IDF + Logistic Regression temel modeli oluşturuldu.
- `data/annotations/all_annotated_reviews.csv` dosyasında 257 yorum için konu ve aciliyet etiketleri bulunuyor.
- Konu modeli henüz eğitilmedi. Sıradaki aşama, etiketli verilerle ilk konu sınıflandırma modelini kurup sınıf bazında değerlendirmek.
- Son eklenen 135 konu/aciliyet etiketi asistan önerisidir ve bağımsız bir insan tarafından doğrulanmamıştır. Bunlar pilot eğitim verisi olarak kullanılmalı; güvenilir test başarısı için ayrıca insan tarafından doğrulanmış test örnekleri gerekir.

Etiket tanımları ve karar kuralları için [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md) dosyasına bakın.

## Veri kaynağı ve lisans

Duygu verisi, [fthbrmnby/turkish_product_reviews](https://huggingface.co/datasets/fthbrmnby/turkish_product_reviews) veri kümesinden alınmıştır. Veri kümesi kartında lisans **CC BY-SA 4.0** olarak belirtilmiştir. Bu projedeki etiketli yorumlar, kaynak yorumların üzerine konu ve aciliyet açıklamaları eklenerek oluşturulmuş türev veridir ve aynı lisans koşullarıyla paylaşılmalıdır. Atıf ve değişiklik bilgileri [`docs/dataset_attribution.md`](docs/dataset_attribution.md) dosyasındadır.

## Kurulum

Python 3.12 ile PowerShell'de:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Temel komutlar

```powershell
.\.venv\Scripts\python.exe .\src\check_annotations.py
.\.venv\Scripts\python.exe .\src\analyze_annotation_distribution.py
```
