import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

NORMALISASI = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak", "tdk": "tidak",
    "gk": "tidak", "g": "tidak", "bgt": "sangat", "bgus": "bagus", "bagu": "bagus",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "krn": "karena",
    "karna": "karena", "tp": "tapi", "tpi": "tapi", "sdh": "sudah", "udh": "sudah",
    "udah": "sudah", "blm": "belum", "jg": "juga", "jga": "juga", "sy": "saya",
    "aq": "saya", "gw": "saya", "trs": "terus", "trus": "terus", "lg": "lagi",
    "sm": "sama", "bs": "bisa", "bsa": "bisa", "klo": "kalau", "kalo": "kalau",
    "emg": "memang", "emang": "memang", "mantap": "mantap", "mantab": "mantap",
    "recomended": "rekomendasi", "recommended": "rekomendasi", "thx": "terima kasih",
    "makasih": "terima kasih", "ok": "oke", "okey": "oke", "dr": "dari", "dlm": "dalam",
    "pake": "pakai", "dpt": "dapat", "sampe": "sampai", "banget": "sangat",
}

_stemmer = StemmerFactory().create_stemmer()
_stopwords = set(StopWordRemoverFactory().get_stop_words())

_stopwords -= {"tidak", "bukan", "belum", "tanpa", "kurang", "jangan"}

_cache_stem = {}


def _stem(kata: str) -> str:
    if kata not in _cache_stem:
        _cache_stem[kata] = _stemmer.stem(kata)
    return _cache_stem[kata]


def bersihkan(teks: str) -> str:
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\.\S+", " ", teks)
    teks = re.sub(r"@\w+|#\w+", " ", teks)
    teks = re.sub(r"(.)\1{2,}", r"\1\1", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


def preprocess(teks: str) -> str:
    teks = bersihkan(teks)
    token = teks.split()
    token = [re.sub(r"([bcdfghjklmnpqrstvwxyz])\1+$", r"\1", t) for t in token]   # baguss -> bagus
    token = [NORMALISASI.get(t, t) for t in token]
    token = [t for t in token if t not in _stopwords]
    token = [_stem(t) for t in token]
    token = [NORMALISASI.get(t, t) for t in token]
    return " ".join(token)


if __name__ == "__main__":
    contoh = "Barangnya bagusss bgt, pengiriman cepet tp packingnya kurang rapi!! http://x.co"
    print("asli  :", contoh)
    print("hasil :", preprocess(contoh))
