# Son pasajda kanıt var mı?

`python -m src.eval.packed_evidence tests/fixtures/flat_evidence.json`

Çevrimdışı, standart kütüphane ile çalışır. Yeniden sıralama **sonrasındaki** pasajları
üretimdeki tek-belgeli `flat_rag` paketleyicisine verir: atıf başlığı dahil yaklaşık
token maliyeti, pasaj sınırı ve ilk sığmayan pasajda durma davranışı aynıdır. Altın
etiketler paketleyiciye verilmez. Kabul edilen pasajların yalnız **gövdeleri** puanlanır;
atıf başlığı, seçilmiş düğüm, aday listesi ve üretilmiş cevap kanıt değildir.

## Girdi

[Çalıştırılabilir örnek](../tests/fixtures/flat_evidence.json) bir JSON nesnesidir:

- `budget`, `passage_limit`: sırasıyla negatif olmayan yaklaşık token ve pasaj üst sınırları.
- `sources`: her kaynak için kararlı `(dataset, doc_key)`, aynı indeksleme çalışmasının
  tamsayı `document_id` değeri ve **indekslenen metnin sabit bir kopyası** (`text`).
  Aynı kimliği iki belgeye bağlamayın. DB yeniden oluşturulduğunda eşlemeyi yenileyin.
  FinanceBench soru kimliğinden bir belge eşlemesi tahmin etmeyin.
- `cases[].ranked`: sıralı gerçek/sentetik arama çıktıları: `content` ve
  `metadata.document_id`, isteğe bağlı `metadata.path`, `metadata.start_page`.
  Gerçek çalışmada tek sorgunun aynı sıralama çıktısını kaydedin. Örnekteki belgeler
  arası yanıltıcı pasaj yalnızca yanlış kaynağın puan almadığını sınar.
- `cases[].golden`: `to_golden_set` girdisinin **çıktısı** (`dataset`, `query`,
  `document_id`, varsa `evidence_labels: {doc_key, spans}`). Eski etiketsiz girdiler de
  okunur. Kaynak, kimlik ve sıralama kaydını aynı indeks sürümünden alın; bunları kaydetme
  veya yeni bir veri kümesi indirme bu aracın işi değildir.

## Sonucu okuma

`labels` girdi sırasındadır. Tekil metin eşleşmesinde `[start,end)` Python Unicode
karakter konumudur: JSON baytı/PDF sayfası değil, sağlanan kaynak metin üzerindedir.
Sadece doğru belgenin **tek bir** son pasajı, kaynakta tekil olan etiketi birebir içerirse
`hit` çıkar. Birkaç bloğu birleştirmez; boşluk, Unicode veya noktalama normalizasyonu
yapmaz. Çakışan tekrarlar bile `ambiguous_span` olur. Boş etiket `missing_label`,
kaynakta bulunmayan `unmapped_span`, belge eşlemesi olmayan `unmapped_source` olarak
ayrı raporlanır. Son pasajın kendisi kaynak kopyasında yoksa girdi desteklenmez:
belge sürümü veya metin dönüşümü belirsizken puan vermek yerine hata çıkar.

Soru düzeyinde `any_label=hit` en az bir eşleşme; `miss` tüm etiketlerin çözümlenip
hiçbirinin ulaşmaması; `unresolved` isabetsiz ama en az bir çözümsüz etiket;
`no_labels` hiç etiket olmaması demektir. QASPER anotatörlerinin düzleştirilmiş
etiketleri topluca zorunlu değildir. Çıktı tüm dayanakların yeterli olduğunu, cevabın
doğruluğunu, gerçek modelin bağlam sınırını veya hiyerarşik aramanın üstünlüğünü ölçmez.
