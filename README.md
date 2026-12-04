# BMM4111 Makine Öğrenmesi — Dönem Ödevi

**Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme**

Öğrenci: Ad Soyad — Numara
Balıkesir Üniversitesi, Bilgisayar Mühendisliği Bölümü

## Veri kümesi
**Steel Industry Energy Consumption** — UCI Machine Learning Repository (id = 851)
https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption

Güney Kore'deki DAEWOO çelik fabrikasının 2018 yılına ait 15 dakikalık elektrik ölçümleri
(35.040 gözlem). Veri, `01_veri_tanima.py` çalıştırıldığında `ucimlrepo` ile otomatik indirilir.

## Görevler
| Görev | Hedef | Modeller |
|---|---|---|
| Sınıflandırma | `Load_Type` (3 sınıf) | Baseline, Random Forest, ANN (MLP) |
| Regresyon | `Usage_kWh` | Baseline, Ridge, Random Forest |
| Kümeleme | — (gözetimsiz) | K-Means (k = 4) |

`CO2(tCO2)` ve güç faktörü sütunları hedeften türetildiği için özellik olarak kullanılmamıştır
(bkz. `05_sizinti.py`, `kontrol_guc_faktoru.py`).

## Kurulum
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma sırası
Betikler `src/` klasöründen, proje kök klasörü çalışma dizini olacak şekilde çalıştırılır:

| Sıra | Dosya | Açıklama |
|---|---|---|
| 1 | `src/01_veri_tanima.py` | Veriyi indirir, özet istatistikler ve grafikler üretir |
| 2 | `src/02_siniflandirma.py` | Sınıflandırma: CV ile model seçimi, test değerlendirmesi |
| 3 | `src/03_regresyon.py` | Regresyon: CV ile model seçimi, gerçek-tahmin grafiği |
| 4 | `src/04_kumeleme.py` | K-Means, dirsek ve silhouette ile k seçimi, küme profilleri |
| 5 | `src/05_sizinti.py` | Sızıntı deneyleri: türetilmiş değişkenler, rastgele ve zamansal bölme |
| – | `src/kontrol_guc_faktoru.py` | Güç faktöründen tüketimin geri hesaplanabildiğinin kontrolü |
| – | `src/kontrol_etiket_kaymasi.py` | `Load_Type` etiketlerinin aylara göre değişiminin kontrolü |

Ortak ayarlar `src/config.py` (seed, yollar) ve `src/ortak.py` (özellikler, ön işleme) dosyalarındadır.
Grafikler `figures/` klasörüne kaydedilir.

## Yeniden üretilebilirlik
- Tüm rastgelelik `RANDOM_STATE = 42` ile sabitlenmiştir (bölme, CV, modeller, K-Means).
- Ön işleme `Pipeline` içindedir; ölçekleme ve kodlama yalnız eğitim verisinden öğrenilir.
- Paket sürümleri `requirements.txt` dosyasındadır.