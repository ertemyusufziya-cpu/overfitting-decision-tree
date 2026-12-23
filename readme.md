# Aşırı Öğrenme ve Eksik Öğrenme Gözlemi (El Yazısı Rakamlar)

Karar ağacı (`DecisionTreeClassifier`) modelinde `max_depth` değerini **1–20** arasında değiştirerek el yazısı rakamları (0–9) sınıflandıran, eğitim ve test eğrilerini karşılaştırıp eksik öğrenme (underfitting) ile aşırı öğrenme (overfitting) kırılmasını gözlemleyen bireysel ders projesidir. Bonus deney olarak `RandomForestClassifier` modelinde ağaç sayısının (`n_estimators`) performansa etkisi incelenmektedir.

## Problem Tanımı

Bir sınıflandırma modelinin karmaşıklığı (karar ağacı derinliği) arttıkça eğitim verisine uyumu yükselir; ancak belirli bir noktadan sonra model rakamların genel şeklini değil eğitim kümesindeki piksel ayrıntılarını ve gürültüyü ezberlemeye başlar. Bu projede:

* `max_depth` değeri 1'den 20'ye kadar taranarak eğitim ve test metrikleri hesaplanır.
* Eğitim ve test eğrileri aynı grafikte çizilip en uygun derinlik ile aşırı öğrenme bölgesi işaretlenir.
* Tek bir `accuracy` değerine bağlı kalınmadan çok sınıflı (`average="weighted"`) `precision`, `recall`, `f1` ve `train - test` farkı birlikte raporlanır.
* Bonus olarak `RandomForestClassifier` için `n_estimators` (`1..300`) deneyi yürütülür.

## Veri Kaynağı ve Erişim Bilgisi

* **Veri seti:** Optical Recognition of Handwritten Digits (`load_digits()`) — 1.797 örnek, 64 piksel özelliği (`8×8` gri tonlamalı görüntü, `0–16` tam sayı aralığı), 10 sınıf (`0–9`), eksik değer yok.
* **Lisans / kişisel veri:** CC BY 4.0 açık lisanslıdır; gerçek kişi kimlik bilgisi, parola veya API anahtarı içermez.
* **Resmi kaynak (UCI Machine Learning Repository):** Alpaydin, E. & Kaynak, C. (1998). <https://archive.ics.uci.edu/ml/datasets/optical+recognition+of+handwritten+digits> (DOI: `10.24432/C50P49`, erişim tarihi: **23 Aralık 2026**).
* **Scikit-learn belgeleri:** <https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html> (erişim tarihi: **23 Aralık 2026**).

## Klasör Yapısı

```text
overfitting-decision-tree/
├── main.py                    # Veri yükleme, örnek görsel, deneyler, metrik ve grafik üretimi
├── requirements.txt           # Gerekli Python paketleri
├── .gitignore                 # .env, __pycache__ ve sanal ortam hariç tutmaları
├── README.md                  # Proje özeti, kurulum, sonuçlar ve sınırlılıklar
├── NOTLAR.md                  # Geliştirme günlüğü
├── docs/
│   └── akis_semasi.png        # Proje akış şeması
└── outputs/
    ├── ornek_rakamlar.png     # Veri setinden örnek 10 el yazısı rakam (8×8)
    ├── dt_metrics.csv         # max_depth 1–20 tüm eğitim/test metrikleri
    ├── rf_metrics.csv         # Random Forest n_estimators metrikleri (bonus)
    ├── dt_depth_curve.png     # Karar ağacı eğitim-test eğrisi
    ├── rf_estimators_curve.png# Random Forest eğitim-test eğrisi (bonus)
    ├── sonuc_tablosu.md       # README/rapor için özet Markdown tablosu
    └── ozet_sonuclar.json     # En iyi derinlik ve kritik metriklerin JSON özeti
```

## Kurulum ve Çalıştırma

```bash
# 1. Gerekli kütüphaneleri kur
python -m pip install -r requirements.txt

# 2. Deneyleri çalıştır ve outputs/ dosyalarını üret
python main.py
```

## Akış Şeması

## Sonuçlar ve Grafikler

| Model / Ayar | Parametre | Train Accuracy | Test Accuracy | Test Precision | Test Recall | Test F1 | Fark (Train−Test) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree (en iyi) | `max_depth = 10` | `0.9936` | `0.8574` | `0.8630` | `0.8574` | `0.8582` | `0.1362` |
| Decision Tree (en derin) | `max_depth = 20` | `1.0000` | `0.8519` | `0.8565` | `0.8519` | `0.8526` | `0.1481` |
| Random Forest (bonus) | `n_estimators = 300` | `1.0000` | `0.9685` | `0.9694` | `0.9685` | `0.9683` | `0.0315` |

Tüm `max_depth=1..20` sonuçları `outputs/dt_metrics.csv` ve `outputs/sonuc_tablosu.md` dosyalarında, tüm `n_estimators` sonuçları `outputs/rf_metrics.csv` dosyasında, özet bilgiler ise `outputs/ozet_sonuclar.json` dosyasında yer almaktadır. Veri setinden örnek görüntüler `outputs/ornek_rakamlar.png` dosyasındadır.

## Bu Model Neden Ezberlemeye Başladı?

* **Eksik öğrenme (`max_depth = 1–4`):** Ağaç 10 farklı rakamı (0–9) ayırmak için çok basittir; test doğruluğu `0.1926` (`d=1`) ile `0.5852` (`d=4`) arasında kalır.
* **En uygun derinlik (`max_depth = 10`):** Test doğruluğu **`0.8574`**, test F1 skoru **`0.8582`** ile zirveye ulaşır.
* **Aşırı öğrenme (`max_depth = 11–20`):** Derinlik 11'e ulaştığında eğitim doğruluğu **`1.0000`** (%100) olur; ancak ağaç eğitim kümesindeki tekil piksel ayrıntılarını ezberlediği için test doğruluğu **`0.8519`** değerine düşer ve genelleme farkı `0.1481` olarak sabitlenir.
* **Random Forest (Bonus):** Tek ağaç yerine çok sayıda ağacın oylamasına (bagging) dayandığı için 1 ağaçta `0.7704` olan test doğruluğu 100 ağaçta `0.9667`'ye, 300 ağaçta **`0.9685`**'e yükselir; eğitim–test farkı `0.1485`'ten **`0.0315`**'e iner.

## Sınırlılıklar

1. **Düşük görüntü çözünürlüğü:** Görüntüler yalnızca `8×8` piksel boyutundadır; gerçek dünyadaki yüksek çözünürlüklü el yazısı tanıma problemlerine göre oldukça basitleştirilmiştir.
2. **Tek eğitim–test bölmesi:** Çapraz doğrulama (`k-fold CV`) yerine tek bir `random_state=42` bölmesi kullanıldığı için sonuçlar seçilen bölünmeye duyarlıdır.
3. **Sınırlı hiperparametre ve model kapsamı:** Deney yalnızca `max_depth` ve `n_estimators` parametrelerine odaklanır; `min_samples_split`, `min_samples_leaf`, budama (`ccp_alpha`) veya görüntü verilerine daha uygun CNN/SVM gibi modeller karşılaştırılmamıştır.