import io
import os
from collections import Counter

import joblib
import pandas as pd
from flask import Flask, abort, render_template, request, send_from_directory

from preprocess import preprocess
from scraper import ScraperError, ambil_ulasan

app = Flask(__name__)

# Path absolut supaya model ketemu di mana pun aplikasi dijalankan (lokal maupun Vercel)
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")

SENT_LABELS = ["negative", "neutral", "positive"]
mlp_sent = joblib.load(os.path.join(MODEL_DIR, "model_sentimen.pkl"))
tfidf_sent = joblib.load(os.path.join(MODEL_DIR, "tfidf_sentimen.pkl"))

mlp_emo = joblib.load(os.path.join(MODEL_DIR, "model_emosi.pkl"))
tfidf_emo = joblib.load(os.path.join(MODEL_DIR, "tfidf_emosi.pkl"))
EMO_LABELS = joblib.load(os.path.join(MODEL_DIR, "labels_emosi.pkl"))   # urutan alfabet dari train_emosi.py

NAMA_SENT = {"negative": "Negatif", "neutral": "Netral", "positive": "Positif"}
MAKS_ULASAN = 500
KOLOM_TEKS = ["customer review", "review", "ulasan", "komentar", "text", "teks"]
ASET_EVALUASI = {
    "loss_sentimen.png",
    "loss_emosi.png",
    "cm_sentimen_valid.png",
    "cm_sentimen_test.png",
    "cm_emosi_valid.png",
    "cm_emosi_test.png",
}


def prediksi(daftar_teks):
    bersih = [preprocess(t) for t in daftar_teks]

    p_s = mlp_sent.predict_proba(tfidf_sent.transform(bersih))
    p_e = mlp_emo.predict_proba(tfidf_emo.transform(bersih))

    hasil = []
    for teks, ps, pe in zip(daftar_teks, p_s, p_e):
        i_s, i_e = ps.argmax(), pe.argmax()
        hasil.append({
            "teks": teks,
            "sentimen": SENT_LABELS[i_s],
            "conf_sent": round(float(ps[i_s]) * 100, 1),
            "emosi": EMO_LABELS[i_e],
            "conf_emo": round(float(pe[i_e]) * 100, 1),
        })
    return hasil


def ringkas(hasil):
    n = len(hasil)
    c_s = Counter(h["sentimen"] for h in hasil)
    c_e = Counter(h["emosi"] for h in hasil)
    sent = [{"nama": NAMA_SENT[l], "kunci": l, "jumlah": c_s.get(l, 0),
             "persen": round(c_s.get(l, 0) / n * 100, 1)} for l in SENT_LABELS]
    emo = sorted(
        [{"nama": l, "jumlah": c_e.get(l, 0),
          "persen": round(c_e.get(l, 0) / n * 100, 1)} for l in EMO_LABELS],
        key=lambda x: -x["jumlah"])
    return sent, emo


def baca_csv(file_storage):
    mentah = file_storage.read()
    df = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(mentah), encoding=enc, sep=None, engine="python")
            break
        except Exception:
            continue
    if df is None or df.empty:
        raise ValueError("File CSV tidak bisa dibaca atau kosong.")
    kolom = next((c for c in df.columns if str(c).strip().lower() in KOLOM_TEKS), None)
    if kolom is None:
        kolom = df.columns[0]
    return df[kolom].dropna().astype(str).tolist()


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"mode": "link", "error": None, "hasil": None}

    if request.method == "POST":
        mode = request.form.get("mode", "satu")
        ctx["mode"] = mode
        try:
            if mode == "satu":
                teks = request.form.get("teks_satu", "").strip()
                ctx["teks_satu"] = teks
                if not teks:
                    raise ValueError("Teks tidak boleh kosong.")
                daftar = [teks]

            elif mode == "banyak":
                mentah = request.form.get("teks_banyak", "")
                ctx["teks_banyak"] = mentah
                daftar = [b.strip() for b in mentah.splitlines() if b.strip()]
                if not daftar:
                    raise ValueError("Tempel minimal satu ulasan (satu ulasan per baris).")

            elif mode == "link":
                link = request.form.get("link_produk", "").strip()
                ctx["link_produk"] = link
                if not link:
                    raise ValueError("Tempel link produk Tokopedia terlebih dahulu.")
                daftar, info = ambil_ulasan(link, maks=MAKS_ULASAN)
                ctx["info_produk"] = info

            else:  # csv
                f = request.files.get("file_csv")
                if not f or not f.filename:
                    raise ValueError("Pilih file CSV terlebih dahulu.")
                daftar = baca_csv(f)
                if not daftar:
                    raise ValueError("Tidak ada teks ulasan yang ditemukan di CSV.")

            dipotong = len(daftar) > MAKS_ULASAN
            daftar = daftar[:MAKS_ULASAN]

            hasil = prediksi(daftar)
            sent, emo = ringkas(hasil)
            ctx["hasil"] = {
                "total": len(hasil), "dipotong": dipotong, "maks": MAKS_ULASAN,
                "sentimen": sent, "emosi": emo,
                "detail": hasil, "banyak": len(hasil) > 1,
            }
        except (ValueError, ScraperError) as e:
            ctx["error"] = str(e)
        except Exception as e:
            ctx["error"] = f"Terjadi kesalahan: {type(e).__name__}: {e}"

    return render_template("index.html", NAMA_SENT=NAMA_SENT, **ctx)


@app.route("/evaluasi")
def evaluasi():
    # CATATAN: angka di bawah ditulis manual dari hasil training.
    # Kalau model dilatih ulang, perbarui angkanya agar sama dengan Hasil_train*.txt
    model_data = [
        {
            "title": "Sentimen",
            "description": "Klasifikasi ulasan menjadi negatif, netral, atau positif.",
            "validation": {"accuracy": 88.57, "f1_macro": 84.12, "samples": 1260},
            "test": {"accuracy": 77.4, "f1_macro": 73.07, "weighted_f1": 77.0, "samples": 500},
            "classes": [
                {"name": "Negatif", "precision": 73.1, "recall": 90.7, "f1": 81.0, "support": 204},
                {"name": "Netral", "precision": 62.5, "recall": 51.1, "f1": 56.2, "support": 88},
                {"name": "Positif", "precision": 89.7, "recall": 75.5, "f1": 82.0, "support": 208},
            ],
            "loss_image": "loss_sentimen.png",
            "valid_matrix": "cm_sentimen_valid.png",
            "test_matrix": "cm_sentimen_test.png",
        },
        {
            "title": "Emosi",
            "description": "Klasifikasi ulasan ke dalam lima kelas emosi.",
            "validation": {"accuracy": 61.23, "f1_macro": 58.11, "samples": 810},
            "test": {"accuracy": 62.35, "f1_macro": 59.06, "weighted_f1": 62.64, "samples": 810},
            "classes": [
                {"name": "Anger", "precision": 42.0, "recall": 52.4, "f1": 46.6, "support": 105},
                {"name": "Fear", "precision": 52.9, "recall": 45.7, "f1": 49.0, "support": 138},
                {"name": "Happy", "precision": 81.0, "recall": 75.2, "f1": 78.0, "support": 266},
                {"name": "Love", "precision": 56.9, "recall": 64.5, "f1": 60.5, "support": 121},
                {"name": "Sadness", "precision": 61.9, "recall": 60.6, "f1": 61.2, "support": 180},
            ],
            "loss_image": "loss_emosi.png",
            "valid_matrix": "cm_emosi_valid.png",
            "test_matrix": "cm_emosi_test.png",
        },
    ]
    return render_template("evaluasi.html", models=model_data)


@app.route("/evaluasi/grafik/<filename>")
def evaluation_image(filename):
    if filename not in ASET_EVALUASI:
        abort(404)
    return send_from_directory(MODEL_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True)