import os
import json
import math
import time
import uuid
import threading
import csv
from collections import deque
from datetime import datetime, timezone, timedelta
from pathlib import Path

import joblib
import pandas as pd
import paho.mqtt.client as mqtt
import streamlit as st

from fitur_foto import ekstrak_fitur_foto, prediksi_dari_fitur

try:
    from zoneinfo import ZoneInfo

    TZ = ZoneInfo("Asia/Jakarta")
except Exception:  # Windows tanpa paket tzdata: WIB = UTC+7 tetap
    TZ = timezone(timedelta(hours=7))

# =====================================================
# KONFIGURASI (harus sama dengan kode ESP32)
# =====================================================
BASE_DIR = Path(__file__).resolve().parent

MQTT_BROKER = "broker.emqx.io"
MQTT_PORT = 1883
TOPIC_SENSOR = "sic8_draincare/sensor"    # ESP32: "69.51" (jarak saja) ATAU JSON {"distance_cm":69.51,"status":...}
TOPIC_STATUS = "sic8_draincare/status"    # opsional: "NORMAL" / "WARNING" / "CRITICAL"
TOPIC_COMMAND = "sic8_draincare/command"  # hasil prediksi AI; juga perintah "snap" ke ESP32-CAM
TOPIC_CAMERA = "sic8_draincare/camera"    # foto JPEG dari ESP32-CAM (binary)
TOPIK_FOTO = [TOPIC_CAMERA, "esp32cam/foto"]  # "esp32cam/foto" = topic sketch ESP32-CAM buatan teman

LOG_PATH = BASE_DIR / "log_realtime.csv"

# Nama model Gemini. Bisa diganti lewat environment / secrets: GEMINI_MODEL
GEMINI_MODEL_DEFAULT = "gemini-3.8-flash"

# Rentang aturan ESP32 (dipakai untuk peringatan di dashboard)
JARAK_MIN_VALID = 1
JARAK_MAX_VALID = 100

# Nama status versi kode ESP32 teman -> nama standar dashboard
NAMA_STATUS_ESP = {"BAHAYA": "CRITICAL", "SIAGA": "WARNING"}

st.set_page_config(page_title="DRAINCARE AI", layout="wide")
st.title("🌊 DRAINCARE AI - Smart Drainage System")


def waktu_sekarang():
    return datetime.now(TZ).strftime("%H:%M:%S")


# =====================================================
# LOAD MODEL (SATU MODEL: model_draincare.pkl)
# =====================================================
@st.cache_resource
def load_model():
    path = BASE_DIR / "model_draincare.pkl"
    try:
        paket = joblib.load(path)
    except Exception as exc:
        return None, str(exc)

    if not (isinstance(paket, dict) and "model" in paket):
        return None, "Format model_draincare.pkl lama. Jalankan: python training_model.py"

    return paket, ""


@st.cache_resource
def load_model_tren():
    path = BASE_DIR / "model_tren.pkl"
    try:
        if path.exists():
            return joblib.load(path)
    except Exception:
        pass
    return None


model, model_error = load_model()
model_tren = load_model_tren()


# =====================================================
# HELPER
# =====================================================
def parse_payload(raw):
    """
    Terima: 'jarak' | 'jarak,getaran' | JSON {"distance_cm":69.51,"status":"NORMAL",...}
    Return (jarak, getaran, status_esp atau None), atau None kalau tidak valid.
    """
    status_esp = None

    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            jarak_mentah = data.get("distance_cm")
            if jarak_mentah is None:
                return None
            jarak, getaran = float(jarak_mentah), 0.0
            status_esp = data.get("status")
        except (ValueError, TypeError, AttributeError):
            return None
    else:
        parts = [p.strip() for p in raw.split(",")]
        try:
            if len(parts) == 1:
                jarak, getaran = float(parts[0]), 0.0
            elif len(parts) == 2:
                jarak, getaran = float(parts[0]), float(parts[1])
            else:
                return None
        except ValueError:
            return None

    if not (math.isfinite(jarak) and math.isfinite(getaran)):
        return None
    if jarak < 0 or jarak > 400 or getaran < 0:
        return None

    if status_esp:
        status_esp = str(status_esp).upper()
        status_esp = NAMA_STATUS_ESP.get(status_esp, status_esp)

    return jarak, getaran, status_esp


def predict_status(_model, jarak, fitur_foto):
    """Model tunggal: jarak sensor + foto ESP32-CAM -> Normal / Warning / Critical."""
    if fitur_foto is None:
        return "Menunggu foto ESP32-CAM"
    status, _ = prediksi_dari_fitur(_model, jarak, fitur_foto)
    return status.capitalize()


def hitung_tren(_model_tren, recent, jarak, getaran):
    """Jarak mengecil = air naik. Pakai model tren kalau ada, kalau tidak pakai aturan."""
    if _model_tren is not None and len(recent) >= 2:
        try:
            feat = pd.DataFrame(
                [[jarak, recent[-2], getaran]],
                columns=["jarak", "jarak_sebelumnya", "getaran"],
            )
            return str(_model_tren.predict(feat)[0])
        except Exception:
            pass
    if len(recent) < 3:
        return "Mengumpulkan data..."
    delta = recent[-1] - recent[0]
    if delta <= -2:
        return "Naik (aturan)"
    if delta >= 2:
        return "Surut (aturan)"
    return "Stabil (aturan)"


# =====================================================
# MQTT
# =====================================================
@st.cache_resource
def start_mqtt(_model, _model_tren):
    state = {
        "lock": threading.Lock(),
        "current": None,
        "history": deque(maxlen=200),
        "recent": deque(maxlen=5),
        "connection_error": "",
        "msg_count": 0,
        "rejected": 0,
        "last_raw": "(belum ada pesan)",
        "esp_status": None,
        "esp_status_time": None,
        "foto_bytes": None,
        "foto_fitur": None,
        "foto_waktu": None,
        "foto_count": 0,
    }

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            # Subscribe di sini supaya otomatis ulang setelah reconnect
            client.subscribe([(TOPIC_SENSOR, 0), (TOPIC_STATUS, 0)] + [(t, 0) for t in TOPIK_FOTO])
            with state["lock"]:
                state["connection_error"] = ""
        else:
            with state["lock"]:
                state["connection_error"] = str(reason_code)

    def on_message(client, userdata, msg):
        # ---- FOTO dari ESP32-CAM (binary, jangan di-decode jadi teks) ----
        if msg.topic in TOPIK_FOTO:
            data_foto = bytes(msg.payload)
            if data_foto[:2] != b"\xff\xd8":  # bukan JPEG
                return
            try:
                fitur = ekstrak_fitur_foto(data_foto)
            except Exception as exc:
                print(f"Foto tidak bisa dibaca: {exc}")
                return
            with state["lock"]:
                state["foto_bytes"] = data_foto
                state["foto_fitur"] = fitur
                state["foto_waktu"] = time.time()
                state["foto_count"] += 1
            return

        raw = msg.payload.decode("utf-8", errors="replace").strip()
        print("MQTT masuk:", msg.topic, repr(raw))  # tampil di terminal VS Code

        with state["lock"]:
            state["msg_count"] += 1
            state["last_raw"] = f"{msg.topic} -> {raw!r}"

        if msg.topic == TOPIC_STATUS:
            with state["lock"]:
                state["esp_status"] = raw.upper()
                state["esp_status_time"] = time.time()
            return

        if msg.topic != TOPIC_SENSOR:
            return

        parsed = parse_payload(raw)
        if parsed is None:
            with state["lock"]:
                state["rejected"] += 1
            return
        jarak, getaran, status_json = parsed

        if status_json:
            with state["lock"]:
                state["esp_status"] = status_json
                state["esp_status_time"] = time.time()

        with state["lock"]:
            fitur_foto = state["foto_fitur"]

        prediksi = "Model belum tersedia"
        if _model is not None:
            try:
                prediksi = predict_status(_model, jarak, fitur_foto)
            except Exception as exc:
                print(f"Prediksi gagal: {exc}")
                prediksi = "Prediksi gagal"

        with state["lock"]:
            state["recent"].append(jarak)
            recent = list(state["recent"])
            esp_status = state["esp_status"]

        tren = hitung_tren(_model_tren, recent, jarak, getaran)

        data = {
            "waktu": waktu_sekarang(),
            "timestamp": time.time(),
            "jarak": jarak,
            "getaran": getaran,
            "status": prediksi,
            "tren": tren,
        }
        with state["lock"]:
            state["current"] = data
            state["history"].append(data.copy())

        # Log CSV (path absolut, tidak tergantung folder tempat streamlit dijalankan)
        try:
            baru = not LOG_PATH.exists()
            with open(LOG_PATH, "a", newline="") as f:
                w = csv.writer(f)
                if baru:
                    w.writerow(["waktu", "jarak", "getaran", "status_ai", "status_esp32", "tren"])
                w.writerow([data["waktu"], jarak, getaran, prediksi, esp_status or "-", tren])
        except Exception as e:
            print(f"Gagal simpan CSV: {e}")

        if prediksi in ("Normal", "Warning", "Critical"):
            client.publish(TOPIC_COMMAND, prediksi)

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"draincare-dash-{uuid.uuid4().hex[:8]}",
    )
    client.on_connect = on_connect
    client.on_message = on_message
    client.reconnect_delay_set(min_delay=1, max_delay=30)
    client.connect_async(MQTT_BROKER, MQTT_PORT, 60)
    client.loop_start()
    return client, state


client, state = start_mqtt(model, model_tren)

if model_error:
    st.warning(
        f"Model belum bisa dimuat: {model_error}. "
        "Data MQTT tetap ditampilkan. Jalankan training_model.py lalu restart dashboard."
    )
elif model is not None and model.get("dummy"):
    st.warning(
        "⚠️ Model ini masih CONTOH (dilatih dari data dummy). "
        "Latih ulang dengan data ESP32-CAM asli sebelum presentasi: python training_model.py"
    )


def snapshot():
    with state["lock"]:
        return (
            state["current"].copy() if state["current"] else None,
            list(state["history"]),
            state["connection_error"],
            state["msg_count"],
            state["rejected"],
            state["last_raw"],
            state["esp_status"],
        )


def snapshot_foto():
    with state["lock"]:
        return state["foto_bytes"], state["foto_waktu"], state["foto_count"]


# =====================================================
# TAMPILAN REAL-TIME
# =====================================================
@st.fragment(run_every="1s")
def tampilkan_monitoring():
    data, history, error, n_msg, n_rej, last_raw, esp_status = snapshot()

    if client.is_connected():
        st.success("🟢 Terhubung ke broker MQTT (EMQX)")
    else:
        st.warning(f"🟠 Menghubungkan ke broker MQTT... {error}")

    st.caption(
        f"Topic: {TOPIC_SENSOR}, {TOPIC_STATUS}, {TOPIC_CAMERA} · Pesan masuk: {n_msg} · "
        f"Ditolak: {n_rej} · Terakhir: {last_raw}"
    )

    col1, col2, col3, col4 = st.columns(4)

    if data:
        col1.metric("Jarak sensor ke permukaan air", f"{data['jarak']:.1f} cm")

        # Status lokal dari ESP32 (aturan di mikrokontroler)
        if esp_status:
            col2.metric("Status ESP32 (aturan lokal)", esp_status)
        else:
            col2.metric("Status ESP32 (aturan lokal)", "-")

        # Status prediksi AI
        status = data["status"]
        if status == "Critical":
            col3.error(f"Prediksi AI: {status} 🚨")
        elif status == "Warning":
            col3.warning(f"Prediksi AI: {status} ⚠️")
        elif status == "Normal":
            col3.success(f"Prediksi AI: {status} ✅")
        else:
            col3.info(status)

        col4.metric("Tren Air", data.get("tren", "-"))

        age = max(0, time.time() - data["timestamp"])
        st.caption(f"Data terakhir: {data['waktu']} · {age:.0f} detik lalu")
        if age > 10:
            st.warning("Belum ada data baru dari ESP32.")

        if esp_status and status in ("Normal", "Warning", "Critical"):
            if esp_status != status.upper():
                st.warning(
                    f"Prediksi AI ({status}) berbeda dengan status ESP32 ({esp_status}). "
                    "Biasanya terjadi di dekat batas jarak 10 cm atau 50 cm."
                )

        if not JARAK_MIN_VALID <= data["jarak"] <= JARAK_MAX_VALID:
            st.warning(
                f"Jarak di luar rentang {JARAK_MIN_VALID}–{JARAK_MAX_VALID} cm. "
                "Prediksi AI belum tervalidasi untuk pembacaan ini."
            )
        st.caption(
            "Sensor getaran belum dipasang. LED dan buzzer bekerja menurut aturan lokal ESP32."
        )
    else:
        st.info("Menunggu data dari ESP32... Pastikan ESP32 menyala dan terhubung WiFi/MQTT.")

    # ---- Foto terbaru dari ESP32-CAM ----
    st.subheader("📷 Foto Terbaru (ESP32-CAM)")
    foto, foto_waktu, n_foto = snapshot_foto()

    if foto:
        umur = max(0, time.time() - foto_waktu)
        jam = datetime.fromtimestamp(foto_waktu, TZ).strftime("%H:%M:%S")
        st.image(
            foto,
            caption=f"Diambil pukul {jam} WIB · {umur:.0f} detik lalu · total {n_foto} foto",
            width=480,
        )
        if umur > 20:
            st.warning("Foto belum diperbarui. Cek ESP32-CAM.")
    else:
        st.info("Menunggu foto dari ESP32-CAM...")

    if st.button("Ambil foto sekarang", key="btn_snap"):
        client.publish(TOPIC_COMMAND, "snap")

    if history:
        st.subheader("Grafik Real-Time Jarak")
        df = pd.DataFrame(history).tail(100)
        chart = df[["waktu", "jarak"]].copy()
        chart["Batas Critical (10 cm)"] = 10
        chart["Batas Warning (50 cm)"] = 50
        chart = chart.rename(columns={"jarak": "Jarak (cm)"})
        st.line_chart(chart.set_index("waktu"))


tampilkan_monitoring()

# =====================================================
# GEMINI (opsional)
# =====================================================
st.divider()
st.subheader("🤖 Tanya AI Assistant")
tanya = st.text_input("Contoh: Kenapa statusnya berubah jadi Critical?")
if st.button("Tanya AI"):
    data, _, _, _, _, _, esp_status = snapshot()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not tanya.strip():
        st.info("Isi pertanyaan terlebih dahulu.")
    elif not data:
        st.info("Tunggu data dari ESP32.")
    elif not api_key:
        st.info("Gemini belum dikonfigurasi (GEMINI_API_KEY). Monitoring MQTT tetap berjalan.")
    else:
        try:
            import google.generativeai as genai

            genai.configure(api_key=api_key)
            # Set GEMINI_MODEL di environment kalau nama model default sudah tidak tersedia.
            llm = genai.GenerativeModel(os.environ.get("GEMINI_MODEL", GEMINI_MODEL_DEFAULT))
            context = (
                f"Jarak sensor ke permukaan air: {data['jarak']:.1f} cm "
                "(jarak kecil berarti air tinggi). "
                f"Status ESP32: {esp_status or '-'}. "
                f"Prediksi AI: {data['status']}. "
                f"Tren: {data.get('tren', '-')}. "
                "Aturan ESP32: Critical 1-10 cm, Warning 10-50 cm, Normal 50-100 cm."
            )
            with st.spinner("AI sedang menganalisis..."):
                response = llm.generate_content(f"{context}\nJawab pertanyaan ini: {tanya}")
            st.info(response.text)
        except Exception as exc:
            st.error(f"Gemini belum dapat menjawab: {exc}")