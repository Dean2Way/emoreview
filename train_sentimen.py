import csv

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score)
from sklearn.neural_network import MLPClassifier
from sklearn.utils import resample
from sklearn.model_selection import train_test_split

from preprocess import preprocess

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}


# ---------------------------------------------------------------- 1. LOAD DATA
def load(path):
    return pd.read_csv(path, sep="\t", header=None, names=["text", "label"], 
                        quoting=csv.QUOTE_NONE, encoding="utf-8").dropna()


train = load("data/train_preprocess.tsv")
valid = load("data/valid_preprocess.tsv")
test = load("data/test_preprocess.tsv")

prd = pd.read_csv("data/PRDECT-ID%20Dataset.csv")[["Customer Review", "Sentiment"]].dropna()
prd.columns = ["text", "label"]
prd["label"] = prd["label"].str.strip().str.lower()        # positive / negative
prd_train, _ = train_test_split(prd, test_size=0.30, stratify=prd["label"], random_state=42)
train = pd.concat([train, prd_train], ignore_index=True)    # valid & test SmSA tidak diubah

print("Jumlah train:", len(train))
print(train["label"].value_counts(), "\n")

# ---------------------------------------------------------------- 2. PREPROCESSING (pakai cache)
CACHE = "models/cache_clean_sentimen.pkl"
try:
    train["clean"], valid["clean"], test["clean"] = joblib.load(CACHE)
    print("Preprocessing dimuat dari cache.")
except FileNotFoundError:
    print("Preprocessing (stemming pertama kali agak lama, tunggu)...")
    for df in (train, valid, test):
        df["clean"] = df["text"].apply(preprocess)
    joblib.dump((train["clean"], valid["clean"], test["clean"]), CACHE)

# ---------------------------------------------------------------- 3. TF-IDF
tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=2)
tfidf.fit(train["clean"])                      # fit HANYA di train

# ---------------------------------------------------------------- 4. IMBALANCE
# Kelas neutral sedikit -> oversample di data TRAIN saja
maks = train["label"].value_counts().max()
bagian = [resample(train[train["label"] == lab], replace=True,
                   n_samples=maks, random_state=42) for lab in LABELS]
train_bal = pd.concat(bagian).sample(frac=1, random_state=42)
X_bal = tfidf.transform(train_bal["clean"])
y_bal = train_bal["label"].map(LABEL2ID)

# ---------------------------------------------------------------- 5. TRAIN MLP
mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                    early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=5, max_iter=50, random_state=42,
                    verbose=True)
mlp.fit(X_bal, y_bal)

plt.figure()
plt.plot(mlp.loss_curve_)
plt.title("Kurva loss training - Model sentimen")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("models/loss_sentimen.png", dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------- 6. EVALUASI
def evaluasi(df, nama):
    pred = [LABELS[i] for i in mlp.predict(tfidf.transform(df["clean"]))]
    print(f"\n===== {nama} =====")
    print("Accuracy :", round(accuracy_score(df["label"], pred), 4))
    print("F1 macro :", round(f1_score(df["label"], pred, average="macro"), 4))
    print(classification_report(df["label"], pred, labels=LABELS, digits=3))
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(df["label"], pred, labels=LABELS,
                                            ax=ax, cmap="Blues")
    ax.set_title(f"Confusion matrix - {nama}")
    fig.savefig(f"models/cm_sentimen_{nama}.png", dpi=150, bbox_inches="tight")


evaluasi(valid, "valid")
evaluasi(test, "test")

# ---------------------------------------------------------------- 7. SIMPAN
joblib.dump(mlp, "models/model_sentimen.pkl")
joblib.dump(tfidf, "models/tfidf_sentimen.pkl")
print("\nModel tersimpan di folder models")

# ---------------------------------------------------------------- 8. UJI TEKS BARU
contoh = [
    "barangnya bagus banget, pengiriman cepat, penjual ramah",
    "kecewa berat, barang rusak dan tidak sesuai foto",
    "barang sudah sampai, belum dicoba",
]
for k in contoh:
    p = LABELS[mlp.predict(tfidf.transform([preprocess(k)]))[0]]
    print(f"{p:9s} <- {k}")