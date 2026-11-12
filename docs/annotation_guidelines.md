# Yorum Etiketleme Kuralları

## Genel
- Her yorumda tek bir ana konu seç.
- Konuyu, yorumun genel olarak olumlu veya olumsuz olmasına göre değil, bahsettiği asıl meseleye göre seç.
- Duygu, konu ve aciliyet birbirinden farklı etiketlerdir.
- Bir yoruma karar vermek için yeterli bilgi yoksa `belirsiz` kullan.
- Konu izin verilen başlıklara uymuyorsa `diger` kullan.

## Konu etiketleri

- `kargo_teslimat`: Kargonun geç, erken, eksik veya hasarlı ulaşması; teslimat süreci.
- `urun_kalite_performans`: Ürünün kalitesi, dayanıklılığı, çalışması veya beklenen işi yapması.
- `fiyat_deger`: Ürünün fiyatı, pahalı/ucuz olması veya fiyatına değip değmemesi.
- `kullanim_tasarim_uyumluluk`: Kurulum, kullanım kolaylığı, tasarım, ölçü/beden uyumu veya başka bir şeyle uyumluluk.
- `satici_iade_garanti`: Satıcı, garanti, değişim veya iade süreci.
- `diger`: Belirgin olan konu yukarıdaki başlıklara girmiyor.
- `belirsiz`: Yorumdan ana konuyu anlayacak kadar bilgi yok.

Birden fazla konu varsa, yorumdaki ana şikâyeti veya övgüyü seç.
Örnek: Kargo geç gelmiş ama ürün iyi çalışıyorsa ana şikâyet gecikmeyse `kargo_teslimat` seç.

## Aciliyet etiketleri

Aciliyet, yorumun olumlu veya olumsuz olduğunu değil, ne kadar hızlı ele alınması gerektiğini anlatır.

- `yok`: Acil müdahale gerektiren bir sorun belirtilmiyor.
- `dusuk`: Küçük rahatsızlık veya düşük etkili sorun.
- `orta`: Kullanımı belirgin biçimde zorlaştıran ya da çözüm gerektiren sorun.
- `yuksek`: Güvenlik, yaralanma, yangın, patlama veya ciddi zarar ihtimali.
- `belirsiz`: Aciliyeti yorumdan anlayacak kadar bilgi yok.
## Etiketlerin birbirinden bağımsızlığı

- `sentiment`, kaynağın yorum için verdiği genel olumlu/olumsuz etiketidir.
- `topic`, yorumun ana konusudur.
- `urgency`, yorumdaki sorunun önceliğidir.
- Olumlu etiketli bir yorumda ciddi bir sorun anlatılabilir. Örneğin genel olarak ürünü beğenen biri, şarj adaptörünün elektrik çarptığını da yazabilir. Bu durumda kaynak `sentiment` değerini koru; konuyu ve aciliyeti metindeki soruna göre belirle.
- “Elimde patladı” gibi deyimleri gerçek patlama olarak yorumlama. Ürünün gerçekten patladığı bağlamdan anlaşılmalı.