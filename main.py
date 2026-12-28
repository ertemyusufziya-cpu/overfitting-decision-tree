import json
from pathlib import Path
from typing import cast
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils import Bunch

OUTPUT_DIR = Path("outputs")


def veri_yukle_ve_bol(test_size=0.30, random_state=42):
    """El yazısı rakamlar (load_digits) veri setini yükler ve eğitim/test olarak ayırır."""
    veri = cast(Bunch, load_digits())
    X, y = veri.data, veri.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return veri, X_train, X_test, y_train, y_test


def ornek_rakamlari_kaydet(veri, dosya_yolu):
    """Sunumda göstermek için ilk 10 el yazısı rakam örneğini görselleştirir."""
    fig, eksenler = plt.subplots(2, 5, figsize=(8, 3.6))
    for idx, ax in enumerate(eksenler.flat):
        ax.imshow(veri.images[idx], cmap="gray_r")
        ax.set_title(f"Etiket: {veri.target[idx]}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Veri Setinden Örnek El Yazısı Rakamlar (8×8 Piksel)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(dosya_yolu, dpi=150)
    plt.close()


def metrikleri_hesapla(y_gercek, y_tahmin):
    """Çok sınıflı sınıflandırma için accuracy, precision, recall ve F1 döndürür."""
    return {
        "accuracy": round(float(accuracy_score(y_gercek, y_tahmin)), 4),
        "precision": round(float(precision_score(y_gercek, y_tahmin, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_gercek, y_tahmin, average="weighted", zero_division=0)), 4),
        "f1": round(float(f1_score(y_gercek, y_tahmin, average="weighted", zero_division=0)), 4),
    }


def karar_agaci_deneyi(X_train, X_test, y_train, y_test, max_derinlik=20):
    """max_depth 1..max_derinlik aralığında eğitim ve test metriklerini hesaplar."""
    satirlar = []
    for d in range(1, max_derinlik + 1):
        model = DecisionTreeClassifier(max_depth=d, random_state=42)
        model.fit(X_train, y_train)

        tr = metrikleri_hesapla(y_train, model.predict(X_train))
        te = metrikleri_hesapla(y_test, model.predict(X_test))

        satirlar.append({
            "max_depth": d,
            "train_accuracy": tr["accuracy"],
            "test_accuracy": te["accuracy"],
            "train_precision": tr["precision"],
            "test_precision": te["precision"],
            "train_recall": tr["recall"],
            "test_recall": te["recall"],
            "train_f1": tr["f1"],
            "test_f1": te["f1"],
            "acc_fark": round(tr["accuracy"] - te["accuracy"], 4),
        })
    return pd.DataFrame(satirlar)


def en_iyi_derinligi_bul(df_dt):
    """En yüksek test F1/accuracy skoruna sahip en sığ (basit) derinliği seçer."""
    sirali = df_dt.sort_values(
        by=["test_f1", "test_accuracy", "max_depth"],
        ascending=[False, False, True],
    )
    return sirali.iloc[0]


def dt_grafigi_kaydet(df_dt, en_iyi_satir, dosya_yolu):
    """Karar ağacı eğitim-test eğrisini kırılma noktası ve bölgelerle çizer."""
    en_iyi_d = int(en_iyi_satir["max_depth"])
    en_iyi_test = float(en_iyi_satir["test_accuracy"])

    plt.figure(figsize=(10, 5.5))
    plt.plot(df_dt["max_depth"], df_dt["train_accuracy"], marker="o", label="Eğitim Accuracy")
    plt.plot(df_dt["max_depth"], df_dt["test_accuracy"], marker="s", label="Test Accuracy")

    plt.axvline(en_iyi_d, color="green", linestyle="--", label=f"En uygun derinlik (d={en_iyi_d})")
    plt.scatter([en_iyi_d], [en_iyi_test], color="red", s=110, zorder=5)
    plt.annotate(
        f"En iyi nokta\nd={en_iyi_d}, acc={en_iyi_test:.3f}",
        xy=(en_iyi_d, en_iyi_test),
        xytext=(max(en_iyi_d - 4.5, 2), en_iyi_test - 0.16),
        arrowprops=dict(arrowstyle="->", color="red"),
    )

    plt.axvspan(1, en_iyi_d, color="blue", alpha=0.05, label="Eksik öğrenme → Denge")
    plt.axvspan(en_iyi_d, 20, color="red", alpha=0.06, label="Aşırı öğrenme eğilimi")

    plt.title("Karar Ağacı (El Yazısı Rakamlar): max_depth Değerine Göre Eğitim ve Test Accuracy")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.xticks(range(1, 21))
    plt.ylim(0.10, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(dosya_yolu, dpi=150)
    plt.close()


def random_forest_deneyi(X_train, X_test, y_train, y_test, n_listesi):
    """Bonus: Random Forest için farklı n_estimators değerlerini test eder."""
    satirlar = []
    for n in n_listesi:
        model = RandomForestClassifier(n_estimators=n, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        tr = metrikleri_hesapla(y_train, model.predict(X_train))
        te = metrikleri_hesapla(y_test, model.predict(X_test))

        satirlar.append({
            "n_estimators": n,
            "train_accuracy": tr["accuracy"],
            "test_accuracy": te["accuracy"],
            "train_precision": tr["precision"],
            "test_precision": te["precision"],
            "train_recall": tr["recall"],
            "test_recall": te["recall"],
            "train_f1": tr["f1"],
            "test_f1": te["f1"],
            "acc_fark": round(tr["accuracy"] - te["accuracy"], 4),
        })
    return pd.DataFrame(satirlar)


def rf_grafigi_kaydet(df_rf, dosya_yolu):
    """Bonus: Random Forest eğitim ve test skorlarını n_estimators'a göre çizer."""
    plt.figure(figsize=(10, 5))
    plt.plot(df_rf["n_estimators"], df_rf["train_accuracy"], marker="o", label="Eğitim Accuracy")
    plt.plot(df_rf["n_estimators"], df_rf["test_accuracy"], marker="s", label="Test Accuracy")
    plt.title("Random Forest (Bonus): n_estimators Değerine Göre Eğitim ve Test Accuracy")
    plt.xlabel("n_estimators (Ağaç Sayısı)")
    plt.ylabel("Accuracy")
    plt.ylim(0.65, 1.03)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(dosya_yolu, dpi=150)
    plt.close()


def markdown_tablo_yaz(df, sutunlar, dosya_yolu):
    """DataFrame'in seçili sütunlarını README için Markdown tablosu olarak kaydeder."""
    alt_df = df[sutunlar]
    baslik = "| " + " | ".join(alt_df.columns) + " |"
    ayrac = "| " + " | ".join(["---"] * len(alt_df.columns)) + " |"
    satirlar = [
        "| " + " | ".join(str(deger) for deger in satir) + " |"
        for satir in alt_df.itertuples(index=False, name=None)
    ]
    dosya_yolu.write_text("\n".join([baslik, ayrac] + satirlar), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    veri, X_train, X_test, y_train, y_test = veri_yukle_ve_bol()
    ornek_rakamlari_kaydet(veri, OUTPUT_DIR / "ornek_rakamlar.png")

    # 1. Decision Tree deneyi
    df_dt = karar_agaci_deneyi(X_train, X_test, y_train, y_test, max_derinlik=20)
    df_dt.to_csv(OUTPUT_DIR / "dt_metrics.csv", index=False)

    en_iyi_satir = en_iyi_derinligi_bul(df_dt)
    dt_grafigi_kaydet(df_dt, en_iyi_satir, OUTPUT_DIR / "dt_depth_curve.png")

    markdown_tablo_yaz(
        df_dt,
        ["max_depth", "train_accuracy", "test_accuracy", "test_precision", "test_recall", "test_f1", "acc_fark"],
        OUTPUT_DIR / "sonuc_tablosu.md",
    )

    # 2. Bonus: Random Forest deneyi
    n_listesi = [1, 5, 10, 20, 40, 60, 100, 150, 200, 300]
    df_rf = random_forest_deneyi(X_train, X_test, y_train, y_test, n_listesi)
    df_rf.to_csv(OUTPUT_DIR / "rf_metrics.csv", index=False)
    rf_grafigi_kaydet(df_rf, OUTPUT_DIR / "rf_estimators_curve.png")

    en_iyi_rf = df_rf.sort_values(
        by=["test_f1", "test_accuracy", "n_estimators"],
        ascending=[False, False, True],
    ).iloc[0]

    # 3. Özet JSON çıktısı
    ozet = {
        "veri_seti": "Optical Recognition of Handwritten Digits - sklearn.datasets.load_digits",
        "ornek_ozellik_sinif": "1797 örnek, 64 piksel özelliği (8x8), 10 sınıf (0-9)",
        "egitim_test_orani": "70/30 (stratify=True, random_state=42)",
        "metrik_ortalama": "weighted (çok sınıflı)",
        "decision_tree_en_iyi": {
            "max_depth": int(en_iyi_satir["max_depth"]),
            "train_accuracy": float(en_iyi_satir["train_accuracy"]),
            "test_accuracy": float(en_iyi_satir["test_accuracy"]),
            "test_precision": float(en_iyi_satir["test_precision"]),
            "test_recall": float(en_iyi_satir["test_recall"]),
            "test_f1": float(en_iyi_satir["test_f1"]),
            "acc_fark": float(en_iyi_satir["acc_fark"]),
        },
        "decision_tree_max_depth_20": {
            "train_accuracy": float(df_dt.iloc[-1]["train_accuracy"]),
            "test_accuracy": float(df_dt.iloc[-1]["test_accuracy"]),
            "acc_fark": float(df_dt.iloc[-1]["acc_fark"]),
        },
        "random_forest_en_iyi": {
            "n_estimators": int(en_iyi_rf["n_estimators"]),
            "train_accuracy": float(en_iyi_rf["train_accuracy"]),
            "test_accuracy": float(en_iyi_rf["test_accuracy"]),
            "test_precision": float(en_iyi_rf["test_precision"]),
            "test_recall": float(en_iyi_rf["test_recall"]),
            "test_f1": float(en_iyi_rf["test_f1"]),
        },
    }
    (OUTPUT_DIR / "ozet_sonuclar.json").write_text(
        json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Tamamlandı! Üretilen dosyalar:")
    for dosya in sorted(OUTPUT_DIR.iterdir()):
        if dosya.name != ".gitkeep":
            print(f" - {dosya}")


if __name__ == "__main__":
    main()
