# Aegis RAG — Aşamalı Değerlendirme Planı (paper için)

> **Amaç:** "Tamamen yerel, 16GB donanımda, frontier doğruluğunun %X'i" iddiasını **ölçülmüş
> sayılarla** kanıtlamak. Her aşama bir **karar kapısı** içerir: geçemezsek sonraki aşamaya
> geçmek boşa emektir.
>
> **Protokol:** Kullanıcı bir aşamayı koşar → sonucu (rapor dosyası / ekran çıktısı) bildirir →
> asistan bu dosyanın ilgili tablosunu doldurur + yorumlar. Paper yazımında **tek kaynak** budur.
>
> **Durum:** Aşama 0 bekliyor. Bu oturuma kadar hiçbir şey canlı modelle koşulmadı (119 birim test geçiyor).

---

## 0. Her koşuda kaydedilecek üst-veri (tekrar-üretilebilirlik)

Paper'da tablo altına gidecek; **her aşamada not al:**

| Alan | Nasıl bulunur |
|---|---|
| Git commit | `git rev-parse --short HEAD` |
| LLM modeli + sürüm | `ollama list` (örn. `qwen3:8b`) |
| Embedding modeli | `config.EMBED_MODEL` (varsayılan `bge-m3`) |
| Parser | `config.PARSER` (`auto` / `docling` / `pymupdf`) |
| Dataset + split | örn. QASPER dev, N paper / N soru |
| Donanım | CPU/GPU, RAM (16GB) |
| Sıcaklık | `SYNTHESIS_TEMPERATURE` (0.0 olmalı) |
| Tarih | — |

> ⚠️ **Sıcaklık 0.0 olmalı.** Değilse sayılar koşudan koşuya oynar ve ablation Δ'sı anlamsızlaşır.
> ⚠️ Embedding modeli değişirse **tüm belgeler yeniden indekslenmeli** (koleksiyon otomatik sıfırlanır).

---

## Aşama 0 — Duman testi (canlı boru hattı çalışıyor mu?)

**Neden:** Faz 5–6'da çok şey değişti (çok-belge refactor'ü, prompt'ların taşınması, sıcaklık,
sağlayıcı kapısı) ve **hiçbiri canlı modelle koşulmadı.** Büyük koşudan önce plumbing doğrulanmalı.

**Nasıl:**
```powershell
aegis serve                      # ayrı terminal
# UI'dan veya CLI'dan tek belge indeksle:
aegis index "C:\Users\mete_\Desktop\Flight-risk-thesis.pdf"
```
Sonra UI'da (`streamlit run src/ui/app.py`) elle 5 soru sor.

**Kontrol listesi:**
- [ ] Belge indeksleniyor, ağaç düğüm sayısı makul (tez ≈ 52)
- [ ] Tek-belge sorgusu alıntılı cevap veriyor
- [ ] Tree Trace descent kararlarını gösteriyor
- [ ] **İki belge seçip** çapraz-belge sorusu → her ikisinden pasaj geliyor *(Faz 5.5, hiç canlı test edilmedi)*
- [ ] Takip sorusu bağlamı koruyor *(soru yoğunlaştırma)*
- [ ] Aynı soruyu 2 kez sor → **cevap birebir aynı** *(sıcaklık 0.0 doğrulaması)*

**Karar kapısı:** Hepsi ✅ değilse **dur**, önce düzelt. Sonuç: _(doldurulacak)_

---

## Aşama 1 — Türkçe regresyon (mevcut golden set)

**Neden:** Faz 5–6 değişiklikleri eski kaliteyi bozdu mu? Elimizdeki tek "önce/sonra" referansı bu.

```powershell
aegis bench          # mevcut tests/golden_set.json (tez soruları)
```

**Karar kapısı:** Önceki fazlardaki sonuçlara göre belirgin düşüş varsa → regresyon avı.

| Tarih | Commit | Pass% | EM% | F1% | p50 | p95 | Not |
|---|---|---|---|---|---|---|---|
| _(doldurulacak)_ | | | | | | | |

---

## Aşama 2 — İngilizce boru hattı doğrulaması (küçük QASPER dilimi)

**Neden:** Yayın sayısı için **değil**; EN yolunun (dil-adaptif prompt'lar, metrikler, yükleyici)
gerçekten çalıştığını görmek için. Küçük tut, hızlı dön.

```powershell
python tools/build_golden_from_dataset.py qasper qasper_dev.json --limit 3
aegis serve
$env:AEGIS_LANG="en"; aegis bench
```

**Kontrol:** Cevaplar **İngilizce** mi? F1 sıfır değil ve %100 değil mi (ikisi de bug işareti)?
Birkaç cevabı **elle** altın cevapla karşılaştır (metrik mantıklı mı?).

**Karar kapısı:** F1 ≈ 0 ise metrik/normalize veya prompt bug'ı var → büyük koşuya geçme.

| Tarih | Commit | N soru | EM% | F1% | Elle denetim notu |
|---|---|---|---|---|---|
| _(doldurulacak)_ | | | | | |

---

## Aşama 3 — Gerçek QASPER koşusu (ilk yayınlanabilir sayı)

**Neden:** İlk citable rakam + saf RAG karşılaştırması.
**Örneklem:** Mümkün olduğunca çok — **hedef ≥100 soru.** 20 soru istatistiksel olarak zayıf.

```powershell
python tools/build_golden_from_dataset.py qasper qasper_dev.json --limit 30
$env:AEGIS_LANG="en"; aegis bench --ablation
```

| Tarih | Commit | N soru | Aegis EM/F1 | Saf RAG EM/F1 | Δ F1 | p50/p95 |
|---|---|---|---|---|---|---|
| _(doldurulacak)_ | | | | | | |

**Karar kapısı:** Δ F1 pozitif mi? Değilse tezin ("yapı kaliteyi taşır") temeli sorgulanır — bu
**kötü haber değil, bulgudur**; nedenini birlikte kazarız.

---

## Aşama 4 — Ablation zinciri (bileşen katkıları)

**Neden:** Paper'ın en çok sorulan tablosu + **6.4'e değer mi kararını bu verir.**

```powershell
$env:AEGIS_LANG="en"; aegis bench --chain     # -> aegis_ablation_chain.md
```

| Kademe | Pass% | EM% | F1% | Δ F1 | Gecikme |
|---|---|---|---|---|---|
| `flat_rag` (saf RAG) | | | | — | |
| `tree_only` (+ağaç) | | | | | |
| `dual` (+çift-hat) | | | | | |
| `heat_prop` (+ısı yayılımı) | | | | | |
| `none` (tam sistem) | | | | | |

**Karar kapısı:** Hangi kademe en büyük Δ'yı veriyor? Sıfır/negatif Δ veren bir mekanizma varsa
paper'da dürüstçe raporla (veya kaldırmayı tartış).

---

## Aşama 5 — FinanceBench (tablo-ağırlıklı)

**Neden:** Tablo-QA zayıflığını **ölçer**; 6.4 (tablo-üçlü embed) kararı buna bağlı.
**Ek iş:** PDF'ler ayrı indirilmeli.

```powershell
python tools/build_golden_from_dataset.py financebench fb.jsonl --pdf-dir ./fb_pdfs --limit 20
$env:AEGIS_LANG="en"; aegis bench --ablation
```

| Tarih | N soru | EM% | F1% | QASPER'a göre fark | Yorum |
|---|---|---|---|---|---|
| _(doldurulacak)_ | | | | | |

**Karar kapısı:** FinanceBench F1 ≪ QASPER F1 ise → **6.4 (tablo-üçlü embed) gerekçelenir**, yaparız.
Fark yoksa 6.4'ü atlarız (boşa emek).

---

## Aşama 6 — Ölçekleme eğrisi (Faz 6.5)

**Neden:** Tezin en güçlü kanıtı: **düz eğri = kaliteyi model değil sistem taşıyor.**

```powershell
ollama pull qwen3:4b ; ollama pull qwen3:14b
# her model için: $env:AEGIS_LLM_MODEL="qwen3:4b"; aegis serve; aegis bench
```

| Model | Parametre | EM% | F1% | p95 | Tepe RAM |
|---|---|---|---|---|---|
| qwen3:4b | 4B | | | | |
| qwen3:8b | 8B | | | | |
| qwen3:14b | 14B | | | | |

> **32B bilinçli dışarıda:** 16GB'a sığmaz. Paper'da "donanım sınırı" olarak dürüstçe not edilecek.

---

## Aşama 7 — Türkçe set (farklılaştırıcı)

**Neden:** İngilizce'de frontier'ı geçemesen bile **"tamamen yerel + Türkçe'de çalışıyor"** ayrı
bir katkıdır. Düşük-kaynaklı dil açısı ulusal/workshop venue için güçlü.

**İş:** Kendi Türkçe belgelerinden ~50 soruluk altın set (soru + altın cevap + `document_id`).

| Tarih | N soru | EM% | F1% | Not |
|---|---|---|---|---|
| _(doldurulacak)_ | | | | |

---

## Paper'a giderken kod dışı kalanlar

- **Dış baseline:** RAPTOR / PageIndex yayınlanmış sayıları — **aynı benchmark split'i** kullandığından emin ol, yoksa karşılaştırma geçersiz.
- **İlgili çalışma (6.7):** Özellikle **RAPTOR ayrımı** net yazılmalı — onlar *sentetik özet ağacı* üretir, Aegis *gerçek belge yapısını* kullanır. Bu ayrım yazılmazsa "RAPTOR'un tekrarı" denip reddedilir.
- **Sınırlılıklar bölümü:** çok-belge modunda ısı haritası yok; Docling sayfa atfı bölüm-seviyesinde; 32B denenemedi; tek dil çifti (TR/EN).
