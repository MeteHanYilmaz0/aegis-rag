# Türkçe kanıt paketleme pilotu (CPU)

Depo kökünde: `python -m experiments.turkish_evidence_pilot`. Model, ağ, ChromaDB, PDF veya ek paket gerektirmez. Test: `python -m unittest tests.test_turkish_evidence_pilot`.

İki özgün kurgusal belge içerir: makara kataloğu ve sahne lambası defteri. Her belge iki başlık altında sekiz **20 kelimelik** pasaj içerir; sekiz sorunun altısı iki pasaj gerektirir. Gerçek belge, kişisel veri, KanıtTR arşivi veya üçüncü taraf korpusu kullanılmaz. Örnekler yöntemlerin farklı davranış göstermesini sınamak için yazıldı; temsilî veya kör bir test kümesi değildir. Doğru belge vaka girdisinde bilinir; deney, belgeler arasında aramayı değil o belgenin içinden bağlam paketlemeyi ölçer.

- Bir soru için Aegis'in BM25+n-gram skoru hedef belgenin **değişmeyen** pasaj gövdelerinde bir defa hesaplanır. Soru dışındaki etiketler, başlık metinleri ve başka belgeler skora girmez. En yüksek pasaj bütün kollarda aynı tohumdur. Skor bağları belge sırasıyla çözülür.
- Tohuma iki pasaj eklenir. **Düz**, bütün diğer pasajlardan seçer. **Komşu**, belge sırasına göre en yakın üç pasajdan; **ağaç**, tohumun gerçek başlığı altındaki üç kardeşten; **karıştırılmış**, aynı aday sayısıyla yaprakların eş boyutlu başlık gruplarına belge içinde yeniden atanmasından seçer. Üç sabit karıştırma, derinliği ve grup kapasitesini korur; metin ve asıl sıralama değişmez. Aynı skor tüm aday seçimlerinde kullanılır.
- Her koşu 3 benzersiz pasaj ve `split()` ile tam **60 kelime** paketler; bu model tokenı değildir. Taşma, kısa paket veya geçersiz etiket hata verir; vaka atlanmaz. JSON'da tohum, aday sayısı, seçilen kimlikler, gerçek kelime adedi, kanıt ve belge başına sonuçlar görünür.
- Tam kanıt, tüm işaretli pasajlar **paketlendiyse** sağlanır. Belge ortalaması eşit ağırlıklıdır. İki silme çifti yalnız negatif kontroldür: gerekli pasaj çıkarıldığında kalan tüm pasajlar bile yeterli olamaz. Silinmiş belgeyle arama yapılmaz. Ana paydaya katılmaz; modelin cevap vermediğini göstermez.

| Kol | 8 sorunun tamamı | 6 iki-kanıt sorusu |
|---|---:|---:|
| Düz | 8/8 | 6/6 |
| Komşu | 6/8 | 4/6 |
| Ağaç | 6/8 | 4/6 |
| Karıştırılmış | 14/24 | 8/18 |

Karıştırma paydaları aynı soruların üç tekrarını içerir. Ağaç ve komşuluk eşit sonuçlandı, fakat farklı ikişer soruyu tamamladı. Bu sonuç Aegis'in üretim motoru, Türkçe veri genellemesi veya başlık ağacının genel üstünlüğü hakkında kanıt değildir.
