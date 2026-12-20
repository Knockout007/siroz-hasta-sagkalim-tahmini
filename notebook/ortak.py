"""
ortak.py

Model notebook'larının ortak kullandığı ayarlar ve yardımcı fonksiyonlar.
Her model notebook'u bu dosyayı içe aktararak aynı veriyi okur, aynı
metrikleri hesaplar ve sonuçlarını aynı biçimde kaydeder. Böylece beş
notebook'ta aynı kod tekrar tekrar yazılmıyor.

Kullanım: from ortak import *
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)

# Proje boyunca değişmeyen ayarlar:
RANDOM_STATE = 42
TEST_ORANI = 0.2
CV_KAT = 5
SKOR = "f1_macro"
HEDEF = "Status"
SINIFLAR = ["C", "CL", "D"]

# Klasör yolları (ortak.py notebook/ klasöründe durur):
KOK = Path(__file__).resolve().parent.parent
HAM_VERI_YOLU = KOK / "veri" / "ham" / "siroz.csv"
ISLENMIS_KLASORU = KOK / "veri" / "islenmis"
GRAFIK_KLASORU = KOK / "ciktilar" / "grafikler"
TABLO_KLASORU = KOK / "ciktilar" / "tablolar"
for klasor in (ISLENMIS_KLASORU, GRAFIK_KLASORU, TABLO_KLASORU):
    klasor.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# Ham veriyi okur.
# Veride eksik değerler bazen boş hücre: 
# ...bazen "NaNN" metni olarak geçtiği için ikisi de eksik değer (NaN) olarak okunur.
def ham_veriyi_oku():
    return pd.read_csv(HAM_VERI_YOLU, na_values=["NaNN"])


# XGBoost sınıfları metin olarak değil 0, 1, 2 olarak ister.
# Bu fonksiyon C, CL, D etiketlerini sayıya çevirir.
def etiketleri_sayiya_cevir(y):
    return y.map({sinif: i for i, sinif in enumerate(SINIFLAR)})


# Model sayısal etiketlerle eğitildiyse (XGBoost) test etiketlerini de aynı biçime getirir.
def _etiketleri_uyumla(model, y):
    if pd.api.types.is_numeric_dtype(pd.Series(model.classes_)):
        return etiketleri_sayiya_cevir(y)
    return y


# Aktif grafiği ciktilar/grafikler altına kaydeder ve ekranda gösterir.
def grafigi_kaydet(dosya_adi):
    plt.tight_layout()
    plt.savefig(GRAFIK_KLASORU / dosya_adi, dpi=150, bbox_inches="tight")
    plt.show()


# 02_veri_on_isleme.ipynb'nin kaydettiği eğitim ve test verisini okur.
# Çıktı: X_egitim, X_test, y_egitim, y_test.
def islenmis_veriyi_oku():
    dosya = ISLENMIS_KLASORU / "X_egitim.csv"
    if not dosya.exists():
        raise FileNotFoundError("İşlenmiş veri yok. Önce 02_veri_on_isleme.ipynb çalıştırılmalı.")
    X_egitim = pd.read_csv(ISLENMIS_KLASORU / "X_egitim.csv")
    X_test = pd.read_csv(ISLENMIS_KLASORU / "X_test.csv")
    y_egitim = pd.read_csv(ISLENMIS_KLASORU / "y_egitim.csv")[HEDEF]
    y_test = pd.read_csv(ISLENMIS_KLASORU / "y_test.csv")[HEDEF]
    return X_egitim, X_test, y_egitim, y_test


# Verilen model için GridSearchCV ile en iyi parametreleri arar.
# Çıktı: eğitilmiş GridSearchCV nesnesi (en iyi model: arama.best_estimator_).
def parametre_ara(model, parametreler, X_egitim, y_egitim):
    arama = GridSearchCV(model, parametreler, cv=CV_KAT, scoring=SKOR, n_jobs=-1)
    arama.fit(X_egitim, y_egitim)
    print("En iyi parametreler:", arama.best_params_)
    print(f"Çapraz doğrulama macro F1: {arama.best_score_:.4f}")
    return arama


# Modelin test verisindeki metriklerini hesaplar.
# Çıktı: metrik sözlüğü.
def metrikleri_hesapla(model, X_test, y_test):
    y_test = _etiketleri_uyumla(model, y_test)
    y_tahmin = model.predict(X_test)
    olasiliklar = model.predict_proba(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_tahmin),
        "precision_macro": precision_score(y_test, y_tahmin, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_tahmin, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_tahmin, average="macro"),
        "roc_auc": roc_auc_score(y_test, olasiliklar, multi_class="ovr", average="macro"),
    }


# Karmaşıklık matrisini ısı haritası olarak çizer ve kaydeder.
def karmasiklik_matrisi_ciz(model, X_test, y_test, model_adi, dosya_adi):
    y_test = _etiketleri_uyumla(model, y_test)
    y_tahmin = model.predict(X_test)
    matris = confusion_matrix(y_test, y_tahmin, labels=model.classes_)
    plt.figure(figsize=(6, 5))
    sns.heatmap(matris, annot=True, fmt="d", cmap="Blues",
                xticklabels=SINIFLAR, yticklabels=SINIFLAR)
    plt.title(f"Karışıklık Matrisi: {model_adi}")
    plt.xlabel("Tahmin Edilen")
    plt.ylabel("Gerçek Değer")
    grafigi_kaydet(dosya_adi)
    print(classification_report(y_test, y_tahmin, labels=model.classes_, target_names=SINIFLAR, zero_division=0))


# Modelin sonuçlarını karşılaştırma notebook'unun okuyacağı dosyalara yazar.
# sonuc_<kod>.csv: metrikler ve parametreler, olasilik_<kod>.csv: test olasılıkları.
def sonucu_kaydet(model_kodu, model_adi, arama, X_test, y_test):
    en_iyi = arama.best_estimator_
    satir = {"model": model_adi, **metrikleri_hesapla(en_iyi, X_test, y_test),
             "cv_f1_macro": arama.best_score_, "en_iyi_parametreler": str(arama.best_params_)}
    pd.DataFrame([satir]).to_csv(TABLO_KLASORU / f"sonuc_{model_kodu}.csv", index=False)
    # Sütun adları her modelde C, CL, D olsun (XGBoost'ta sınıflar 0, 1, 2)
    olasiliklar = pd.DataFrame(en_iyi.predict_proba(X_test), columns=SINIFLAR)
    olasiliklar.to_csv(TABLO_KLASORU / f"olasilik_{model_kodu}.csv", index=False)
    print(f"Sonuçlar kaydedildi: sonuc_{model_kodu}.csv")
    return satir
