import html
import re
import sys
import time
from urllib.parse import urlparse

import requests

try:
    from curl_cffi import requests as cffi_requests
except ImportError:
    cffi_requests = None

ENDPOINT_PDP = "https://gql.tokopedia.com/graphql/PDPGetLayoutQuery"
ENDPOINT_REVIEW = "https://gql.tokopedia.com/graphql/productReviewList"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Referer": "https://www.tokopedia.com/",
    "Origin": "https://www.tokopedia.com",
    "Content-Type": "application/json",
    "Accept": "*/*",
    "X-Source": "tokopedia-lite",
}

QUERY_PDP = (
    "fragment ProductVariant on pdpDataProductVariant { errorCode parentID defaultChild "
    "children { productID } __typename } "
    "query PDPGetLayoutQuery($shopDomain: String, $productKey: String, $layoutID: String, "
    "$apiVersion: Float, $userLocation: pdpUserLocation, $extParam: String, "
    "$tokonow: pdpTokoNow, $deviceID: String) { "
    "pdpGetLayout(shopDomain: $shopDomain, productKey: $productKey, layoutID: $layoutID, "
    "apiVersion: $apiVersion, userLocation: $userLocation, extParam: $extParam, "
    "tokonow: $tokonow, deviceID: $deviceID) { requestID name pdpSession "
    "basicInfo { id: productID } components { name type position "
    "data { ...ProductVariant __typename } __typename } __typename } }"
)

QUERY_REVIEW = """query productReviewList($productID: String!, $page: Int!, $limit: Int!, $sortBy: String, $filterBy: String) {
  productrevGetProductReviewList(productID: $productID, page: $page, limit: $limit, sortBy: $sortBy, filterBy: $filterBy) {
    productID
    list { id: feedbackID message productRating reviewCreateTime __typename }
    hasNext
    totalReviews
    __typename
  }
}"""


class ScraperError(Exception):
    """Error yang pesannya aman ditampilkan langsung ke pengguna."""


# Kombinasi "penyamaran" yang dicoba berurutan kalau Tokopedia memutus koneksi
_PROFIL = [("chrome", None), ("chrome", "v1"), ("chrome124", None),
           ("chrome124", "v1"), ("safari17_0", None)]
_sesi = {}


def _post_cffi(endpoint, payload, headers):
    terakhir = None
    for impers, versi in _PROFIL:
        try:
            if impers not in _sesi:
                sesi = cffi_requests.Session(impersonate=impers)
                try:                       # kunjungi beranda dulu supaya dapat cookie awal
                    sesi.get("https://www.tokopedia.com/", timeout=15)
                except Exception:
                    pass
                _sesi[impers] = sesi
            ekstra = {"http_version": versi} if versi else {}
            return _sesi[impers].post(endpoint, json=payload, headers=headers,
                                      timeout=25, **ekstra)
        except Exception as e:
            terakhir = e
    raise terakhir


def _post(endpoint, payload, tamu_header=None):
    headers = dict(HEADERS)
    if tamu_header:
        headers["X-TKPD-AKAMAI"] = tamu_header
    try:
        if cffi_requests is not None:
            # meniru sidik jari TLS browser Chrome asli, supaya tidak dianggap bot
            headers.pop("User-Agent", None)
            r = _post_cffi(endpoint, payload, headers)
        else:
            r = requests.post(endpoint, json=payload, headers=headers, timeout=25)
    except Exception as e:
        nama = type(e).__name__
        if "Timeout" in nama:
            raise ScraperError("Tokopedia tidak membalas (timeout). Biasanya ini karena permintaan "
                               "dianggap bot. Pasang curl_cffi (pip install curl_cffi) lalu coba lagi.")
        rincian = str(e).replace("\n", " ")[:300]
        raise ScraperError(f"Gagal menghubungi Tokopedia ({nama}): {rincian}")
    if r.status_code in (403, 429):
        raise ScraperError(f"Tokopedia menolak permintaan (kode {r.status_code}). "
                           "Kemungkinan diblokir sebagai bot. Coba lagi nanti atau pakai mode CSV.")
    if r.status_code != 200:
        raise ScraperError(f"Tokopedia membalas dengan kode {r.status_code}.")
    try:
        return r.json()
    except ValueError:
        raise ScraperError("Balasan Tokopedia bukan data yang diharapkan "
                           "(kemungkinan halaman verifikasi bot).")


def _parse_link(url):
    """Return (shop_domain, product_key). Link pendek (tokopedia.link / tk.tokopedia.com) diikuti."""
    url = url.strip()
    if not re.match(r"^https?://", url):
        url = "https://" + url
    host = urlparse(url).netloc.lower()

    if "tokopedia.com" not in host or host.startswith("tk.") or host.startswith("tokopedia.link"):
        # kemungkinan link pendek hasil tombol "Bagikan" -> ikuti redirect
        try:
            r = requests.get(url, headers=HEADERS, timeout=20, allow_redirects=True)
            url = r.url
        except requests.exceptions.RequestException:
            raise ScraperError("Link tidak bisa dibuka.")

    p = urlparse(url)
    if "tokopedia.com" not in p.netloc.lower():
        raise ScraperError("Link bukan link produk Tokopedia.")
    bagian = [b for b in p.path.split("/") if b]
    if len(bagian) < 2:
        raise ScraperError("Link harus berupa link halaman produk, contoh: "
                           "https://www.tokopedia.com/namatoko/nama-produk")
    return bagian[0], bagian[1]


def ambil_product_id(shop, key):
    payload = {
        "operationName": "PDPGetLayoutQuery",
        "variables": {"shopDomain": shop, "productKey": key, "apiVersion": 1},
        "query": QUERY_PDP,
    }
    data = _post(ENDPOINT_PDP, payload, "pdpGetLayout")
    try:
        return data["data"]["pdpGetLayout"]["basicInfo"]["id"]
    except (KeyError, TypeError):
        return None


def _kandidat_id(shop, key):
    """ID produk: dari PDP, plus angka panjang (15-20 digit) di akhir link sebagai cadangan."""
    kandidat = []
    pid = ambil_product_id(shop, key)
    if pid:
        kandidat.append(str(pid))
    for angka in reversed(re.findall(r"\d{15,20}", key)):
        if angka not in kandidat:
            kandidat.append(angka)
    if not kandidat:
        raise ScraperError("Produk tidak ditemukan. Pastikan link produknya benar dan produk masih ada.")
    return kandidat


def _ulasan_halaman(pid, halaman):
    payload = {
        "operationName": "productReviewList",
        "variables": {"productID": str(pid), "page": halaman, "limit": 20,
                      "sortBy": "", "filterBy": ""},
        "query": QUERY_REVIEW,
    }
    data = _post(ENDPOINT_REVIEW, payload, "productReviewList")
    try:
        return data["data"]["productrevGetProductReviewList"]
    except (KeyError, TypeError):
        return None


def ambil_ulasan(url, maks=200, jeda=0.8, progress=None):
    """
    Return (daftar_teks, info). Hanya ulasan yang ada tulisannya (komentar kosong dibuang).
    """
    shop, key = _parse_link(url)

    # cari ID produk yang menghasilkan ulasan
    pid, blok = None, None
    for kand in _kandidat_id(shop, key):
        b = _ulasan_halaman(kand, 1)
        if b and (b.get("list") or []):
            pid, blok = kand, b
            break
    if blok is None:
        raise ScraperError("Ulasan tidak ditemukan untuk produk ini (ID produk tidak dikenali "
                           "atau format API berubah).")

    hasil, halaman, total = [], 1, None
    while len(hasil) < maks:
        if halaman > 1:
            blok = _ulasan_halaman(pid, halaman)
            if not blok:
                break
        daftar = blok.get("list") or []
        total = blok.get("totalReviews")
        for item in daftar:
            teks = html.unescape(item.get("message") or "").strip()
            if teks:
                hasil.append(teks)
        if progress:
            progress(len(hasil))
        if not blok.get("hasNext") or not daftar:
            break
        halaman += 1
        time.sleep(jeda)

    if not hasil:
        raise ScraperError("Produk ini belum punya ulasan bertulis.")
    return hasil[:maks], {"product_id": pid, "total_ulasan_toko": total, "shop": shop}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Pemakaian: py scraper.py "https://www.tokopedia.com/toko/produk"')
        sys.exit(1)
    try:
        teks, info = ambil_ulasan(sys.argv[1], maks=40, progress=lambda n: print("terkumpul:", n))
        print("\nInfo:", info)
        for t in teks[:5]:
            print("-", t[:120])
        print(f"\nBERHASIL: {len(teks)} ulasan diambil.")
    except ScraperError as e:
        print("\nGAGAL:", e)