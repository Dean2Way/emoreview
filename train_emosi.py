import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.utils import resample

from preprocess import preprocess

# ---------------------------------------------------------------- 1. LOAD DATA
df = pd.read_csv("data/PRDECT-ID%20Dataset.csv")
df = df[["Customer Review", "Emotion"]].dropna()
df.columns = ["text", "label"]
df["label"] = df["label"].astype(str).str.strip()

LABELS = sorted(df["label"].unique())
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
print("Jumlah data:", len(df))
print(df["label"].value_counts(), "\n")

# ---------------------------------------------------------------- 2. SPLIT 70/15/15 (stratified)
train, temp = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
valid, test = train_test_split(temp, test_size=0.50, stratify=temp["label"], random_state=42)
print("train/valid/test:", len(train), len(valid), len(test))

# ---------------------------------------------------------------- 3. PREPROCESSING (pakai cache)
CACHE = "models/cache_clean_emosi.pkl"
try:
    train["clean"], valid["clean"], test["clean"] = joblib.load(CACHE)
    print("Preprocessing dimuat dari cache.")
except FileNotFoundError:
    print("Preprocessing...")
    for d in (train, valid, test):
        d["clean"] = d["text"].apply(preprocess)
    joblib.dump((train["clean"], valid["clean"], test["clean"]), CACHE)

# ---------------------------------------------------------------- 4. TF-IDF
tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=2)
tfidf.fit(train["clean"])

# ---------------------------------------------------------------- 5. IMBALANCE (oversample train saja)
maks = train["label"].value_counts().max()
bagian = [resample(train[train["label"] == lab], replace=True,
                   n_samples=maks, random_state=42) for lab in LABELS]
train_bal = pd.concat(bagian).sample(frac=1, random_state=42)
X_bal = tfidf.transform(train_bal["clean"])
y_bal = train_bal["label"].map(LABEL2ID)

# ---------------------------------------------------------------- 6. TRAIN MLP
mlp = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3,
                    early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=5, max_iter=50, random_state=42, verbose=True)
mlp.fit(X_bal, y_bal)

plt.figure()
plt.plot(mlp.loss_curve_)
plt.title("Kurva loss training - Model emosi")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("models/loss_emosi.png", dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------- 7. EVALUASI
def evaluasi(d, nama):
    pred = [LABELS[i] for i in mlp.predict(tfidf.transform(d["clean"]))]
    print(f"\n===== {nama} =====")
    print("Accuracy :", round(accuracy_score(d["label"], pred), 4))
    print("F1 macro :", round(f1_score(d["label"], pred, average="macro"), 4))
    print(classification_report(d["label"], pred, labels=LABELS, digits=3))
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(d["label"], pred, labels=LABELS,
                                            ax=ax, cmap="Blues")
    ax.set_title(f"Confusion matrix emosi - {nama}")
    fig.savefig(f"models/cm_emosi_{nama}.png", dpi=150, bbox_inches="tight")


evaluasi(valid, "valid")
evaluasi(test, "test")

# ---------------------------------------------------------------- 8. SIMPAN
joblib.dump(mlp, "models/model_emosi.pkl")
joblib.dump(tfidf, "models/tfidf_emosi.pkl")
joblib.dump(LABELS, "models/labels_emosi.pkl")
print("\nModel emosi tersimpan.")

# ---------------------------------------------------------------- 9. UJI TEKS BARU
for k in ["barangnya bagus banget, saya suka sekali",
            "kecewa, barang rusak, penjual tidak bertanggung jawab",
            "sedih banget barangnya tidak sesuai harapan"]:
    p = LABELS[mlp.predict(tfidf.transform([preprocess(k)]))[0]]
    print(f"{p:10s} <- {k}")