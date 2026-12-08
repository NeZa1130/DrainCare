"""
fitur_foto.py
Dipakai bersama oleh training_model.py dan dashboard (app.py / dashboard_mqtt.py).

- ekstrak_fitur_foto(foto)  : foto JPEG -> 26 angka (warna, kecerahan, tepi, pola 3x3)
- prediksi_status(paket, jarak_cm, foto_bytes) : jarak + foto -> status AI

Hanya memakai Pillow dan numpy, jadi ringan untuk Streamlit Cloud.
Tambahkan ke requirements.txt:  pillow  dan  numpy
"""

import io

import numpy as np
from PIL import Image, ImageFile

# Foto dari ESP32-CAM kadang terpotong di tengah jalan. Tetap dicoba dibaca.
ImageFile.LOAD_TRUNCATED_IMAGES = True

UKURAN_ANALISIS = (160, 120)  # lebar x tinggi, foto dikecilkan dulu supaya cepat


def _buat_nama_fitur():
    nama = []

    for kanal in ("R", "G", "B"):
        nama += [f"{kanal}_rata", f"{kanal}_std"]

    for kanal in ("H", "S", "V"):
        nama += [f"{kanal}_rata", f"{kanal}_std"]

    nama += ["terang_p10", "terang_p50", "terang_p90"]
    nama += ["tepi_rata", "tepi_rasio"]

    for i in range(3):
        for j in range(3):
            nama.append(f"blok_{i}{j}")

    return nama


NAMA_FITUR_FOTO = _buat_nama_fitur()
NAMA_FITUR_MODEL = ["jarak_cm"] + NAMA_FITUR_FOTO


def ekstrak_fitur_foto(sumber):
    """sumber = path file (str/Path) atau bytes JPEG. Mengembalikan array 26 angka."""
    if isinstance(sumber, (bytes, bytearray)):
        gambar = Image.open(io.BytesIO(sumber))
    else:
        gambar = Image.open(sumber)

    gambar = gambar.convert("RGB").resize(UKURAN_ANALISIS)

    rgb = np.asarray(gambar, dtype=np.float32) / 255.0
    hsv = np.asarray(gambar.convert("HSV"), dtype=np.float32) / 255.0

    abu = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    fitur = []

    # Warna RGB dan HSV (rata-rata dan sebaran)
    for k in range(3):
        fitur += [rgb[..., k].mean(), rgb[..., k].std()]

    for k in range(3):
        fitur += [hsv[..., k].mean(), hsv[..., k].std()]

    # Kecerahan
    fitur += [float(v) for v in np.percentile(abu, [10, 50, 90])]

    # Tepi (seberapa banyak detail / benda di foto)
    gx = np.abs(np.diff(abu, axis=1))[:-1, :]
    gy = np.abs(np.diff(abu, axis=0))[:, :-1]
    tepi = gx + gy
    fitur += [tepi.mean(), (tepi > 0.1).mean()]

    # Pola kecerahan 3x3 (letak area terang dan gelap)
    tinggi, lebar = abu.shape

    for i in range(3):
        for j in range(3):
            blok = abu[
                i * tinggi // 3:(i + 1) * tinggi // 3,
                j * lebar // 3:(j + 1) * lebar // 3,
            ]
            fitur.append(blok.mean())

    return np.array(fitur, dtype=np.float32)


def prediksi_dari_fitur(paket, jarak_cm, fitur_foto):
    """
    paket      : hasil joblib.load("model_draincare.pkl")
    jarak_cm   : jarak sensor terbaru
    fitur_foto : hasil ekstrak_fitur_foto() dari foto terbaru
    Mengembalikan (status, {status: peluang}).
    """
    x = np.concatenate([[float(jarak_cm)], fitur_foto]).reshape(1, -1)

    model = paket["model"]

    status = str(model.predict(x)[0])
    peluang = {
        str(k): float(p)
        for k, p in zip(model.classes_, model.predict_proba(x)[0])
    }

    return status, peluang


def prediksi_status(paket, jarak_cm, foto_bytes):
    """Sama seperti prediksi_dari_fitur, tapi langsung dari foto JPEG (bytes)."""
    return prediksi_dari_fitur(paket, jarak_cm, ekstrak_fitur_foto(foto_bytes))