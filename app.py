import os
import math
import time
import uuid
import threading
import csv
from collections import deque
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import paho.mqtt.client as mqtt
import streamlit as st

# =====================================================
# KONFIGURASI (harus sama dengan kode ESP32)
# =====================================================
BASE_DIR = Path(__file__).resolve().parent
TZ = ZoneInfo("Asia/Jakarta")  # server cloud memakai UTC, jadi set WIB manual

MQTT_BROKER = "broker.emqx.io"
MQTT_PORT = 1883
TOPIC_SENSOR = "sic8_draincare/sensor"    # payload ESP32: "69.51"
TOPIC_STATUS = "sic8_draincare/status"    # payload ESP32: NORMAL / WARNING / CRITICAL
TOPIC_COMMAND = "sic8_draincare/command"  # hasil prediksi AI (opsional)

LOG_PATH = BASE_DIR / "log_realtime.csv"  # di cloud sifatnya sementara

JARAK_MIN_VALID = 1
JARAK_MAX_VALID = 100

st.set_page_config(page_title="DRAINCARE AI", page_icon="🌊", layout="wide")
st.title("🌊 DRAINCARE AI - Smart Drainage System")


def get_secret(name, default=""):
    """Baca dari Streamlit Secrets (cloud), fallback ke environment (lokal)."""
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.environ.get(name, default).strip()


# =====================================================
# LOAD MODEL
# =====================================================
@st.cache_resource
def load_model():
    path = BASE_DIR / "model_draincare.pkl"
    try:
        return joblib.load(path), ""
    except Exception as exc:
        return None, str(exc)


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
    """Terima 'jarak' atau 'jarak,getaran'. Return (jarak, getaran) atau None."""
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
    return jarak, getaran


def predict_status(_model, jarak, getaran):
    values = {"water_level_cm": jarak, "vibration_level": getaran}
    cols = list(getattr(_model, "feature_names_in_", values.keys()))
    row = pd.DataFrame([[values[c] for c in cols]], columns=cols)
    return str(_model.predict(row)[0])


def hitung_tren(_model_tren, recent, jarak, getaran):
    """Jarak mengecil = air naik."""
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
    }

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            client.subscribe([(TOPIC_SENSOR, 0), (TOPIC_STATUS, 0)])
            with state["lock"]:
                state["connection_error"] = ""
        else:
            with state["lock"]:
                state["connection_error"] = str(reason_code)

    def on_message(client, userdata, msg):
        raw = msg.payload.decode("utf-8", errors="replace").strip()
        with state["lock"]:
            state["msg_count"] += 1
            state["last_raw"] = f"{msg.topic} -> {raw[:40]!r}"

        if msg.topic == TOPIC_STATUS:
            with state["lock"]:
                state["esp_status"] = raw.upper()[:20]
            return
        if msg.topic != TOPIC_SENSOR:
            return

        parsed = parse_payload(raw)
        if parsed is None:
            with state["lock"]:
                state["rejected"] += 1
            return
        jarak, getaran = parsed

        prediksi = "Model belum tersedia"
        if _model is not None:
            try:
                prediksi = predict_status(_model, jarak, getaran)
            except Exception:
                prediksi = "Prediksi gagal"

        with state["lock"]:
            state["recent"].append(jarak)
            recent = list(state["recent"])
            esp_status = state["esp_status"]

        tren = hitung_tren(_model_tren, recent, jarak, getaran)

        data = {
            "waktu": datetime.now(TZ).strftime("%H:%M:%S"),
            "timestamp": time.time(),
            "jarak": jarak,
            "getaran": getaran,
            "status": prediksi,
            "tren": tren,
        }
        with state["lock"]:
            state["current"] = data
            state["history"].append(data.copy())

        # Log CSV: di cloud file ini hilang saat aplikasi restart, jadi gagal tidak masalah.
        try:
            baru = not LOG_PATH.exists()
            with open(LOG_PATH, "a", newline="") as f:
                w = csv.writer(f)
                if baru:
                    w.writerow(["waktu", "jarak", "getaran", "status_ai", "status_esp32", "tren"])
                w.writerow([data["waktu"], jarak, getaran, prediksi, esp_status or "-", tren])
        except Exception:
            pass

        if prediksi in ("Normal", "Warning", "Critical"):
            client.publish(TOPIC_COMMAND, prediksi)

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id=f"draincare-web-{uuid.uuid4().hex[:8]}",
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
        "Data MQTT tetap ditampilkan. Pastikan versi scikit-learn di requirements.txt "
        "sama dengan versi saat training."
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
        f"Pesan masuk: {n_msg} · Ditolak: {n_rej} · Terakhir: {last_raw}"
    )

    col1, col2, col3, col4 = st.columns(4)

    if data:
        col1.metric("Jarak sensor ke permukaan air", f"{data['jarak']:.1f} cm")
        col2.metric("Status ESP32 (aturan lokal)", esp_status or "-")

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
        st.caption(f"Data terakhir: {data['waktu']} WIB · {age:.0f} detik lalu")
        if age > 10:
            st.warning("Belum ada data baru dari ESP32.")

        if esp_status and status in ("Normal", "Warning", "Critical"):
            if esp_status != status.upper():
                st.warning(
                    f"Prediksi AI ({status}) berbeda dengan status ESP32 ({esp_status}). "
                    "Biasanya terjadi di dekat batas 10 cm atau 50 cm."
                )

        if not JARAK_MIN_VALID <= data["jarak"] <= JARAK_MAX_VALID:
            st.warning(
                f"Jarak di luar rentang {JARAK_MIN_VALID}–{JARAK_MAX_VALID} cm. "
                "Prediksi AI belum tervalidasi untuk pembacaan ini."
            )
        st.caption("Sensor getaran belum dipasang. LED dan buzzer mengikuti aturan lokal ESP32.")
    else:
        st.info("Menunggu data dari ESP32... Pastikan ESP32 menyala dan terhubung WiFi/MQTT.")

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
# COBA PREDIKSI AI (simulasi manual)
# =====================================================
def aturan_esp32(jarak):
    if jarak <= 10:
        return "Critical"
    if jarak <= 50:
        return "Warning"
    return "Normal"


def predict_proba_table(_model, jarak, getaran=0.0):
    values = {"water_level_cm": jarak, "vibration_level": getaran}
    cols = list(getattr(_model, "feature_names_in_", values.keys()))
    row = pd.DataFrame([[values[c] for c in cols]], columns=cols)
    return pd.Series(_model.predict_proba(row)[0], index=_model.classes_)


st.divider()
st.subheader("🔮 Coba Prediksi AI (simulasi)")
if model is None:
    st.warning("Model belum dimuat, jadi simulasi prediksi belum bisa dijalankan.")
else:
    nama_model = model.steps[-1][1].__class__.__name__ if hasattr(model, "steps") else model.__class__.__name__
    st.caption(
        f"Model aktif: {nama_model}. Geser jarak untuk melihat prediksi AI "
        "tanpa menunggu data dari ESP32."
    )
    jarak_uji = st.slider("Jarak sensor ke permukaan air (cm)", 1.0, 100.0, 30.0, 0.5)
    try:
        hasil = predict_status(model, jarak_uji, 0.0)
        c1, c2 = st.columns(2)
        if hasil == "Critical":
            c1.error(f"Prediksi AI: {hasil} 🚨")
        elif hasil == "Warning":
            c1.warning(f"Prediksi AI: {hasil} ⚠️")
        else:
            c1.success(f"Prediksi AI: {hasil} ✅")
        c2.info(f"Aturan ESP32 untuk jarak ini: {aturan_esp32(jarak_uji)}")
        if hasattr(model, "predict_proba"):
            st.caption("Keyakinan model per kelas (0 sampai 1):")
            st.bar_chart(predict_proba_table(model, jarak_uji))
    except Exception as exc:
        st.error(f"Prediksi gagal: {exc}")

# =====================================================
# GEMINI (opsional)
# =====================================================
st.divider()
st.subheader("🤖 Tanya AI Assistant")
tanya = st.text_input("Contoh: Kenapa statusnya berubah jadi Critical?")
if st.button("Tanya AI"):
    data, _, _, _, _, _, esp_status = snapshot()
    api_key = get_secret("GEMINI_API_KEY")
    if not tanya.strip():
        st.info("Isi pertanyaan terlebih dahulu.")
    elif not data:
        st.info("Tunggu data dari ESP32.")
    elif not api_key:
        st.info("Gemini belum dikonfigurasi (GEMINI_API_KEY). Monitoring tetap berjalan.")
    else:
        try:
            import google.generativeai as genai

            genai.configure(api_key=api_key)
            llm = genai.GenerativeModel(get_secret("GEMINI_MODEL", "gemini-1.5-flash"))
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
