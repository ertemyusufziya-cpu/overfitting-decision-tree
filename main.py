from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

OUTPUT_DIR = Path("outputs")


def veri_yukle_ve_bol(test_size=0.30, random_state=42):
    """Breast Cancer Wisconsin veri setini yükler ve eğitim/test olarak ayırır."""
    veri = load_breast_cancer()
    X, y = veri.data, veri.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def metrikleri_hesapla(y_gercek, y_tahmin):
    """İkili sınıflandırma için accuracy, precision, recall ve f1 döndürür."""
    return {
        "accuracy": round(accuracy_score(y_gercek, y_tahmin), 4),
        "precision": round(precision_score(y_gercek, y_tahmin), 4),
        "recall": round(recall_score(y_gercek, y_tahmin), 4),
        "f1": round(f1_score(y_gercek, y_tahmin), 4),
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


def grafigi_kaydet(df_dt, dosya_yolu):
    """Eğitim ve test doğruluk skorlarını aynı grafikte çizip kaydeder."""
    plt.figure(figsize=(10, 5))
    plt.plot(df_dt["max_depth"], df_dt["train_accuracy"], marker="o", label="Eğitim Accuracy")
    plt.plot(df_dt["max_depth"], df_dt["test_accuracy"], marker="s", label="Test Accuracy")
    plt.title("Karar Ağacı: max_depth Değerine Göre Eğitim ve Test Skorları")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.xticks(range(1, 21))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(dosya_yolu, dpi=150)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = veri_yukle_ve_bol()
    df_dt = karar_agaci_deneyi(X_train, X_test, y_train, y_test, max_derinlik=20)

    df_dt.to_csv(OUTPUT_DIR / "dt_metrics.csv", index=False)
    grafigi_kaydet(df_dt, OUTPUT_DIR / "dt_depth_curve.png")
    print("Tamamlandı. Çıktılar 'outputs/' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
