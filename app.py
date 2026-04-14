import streamlit as st
import pickle
import pandas as pd
import numpy as np
from datetime import datetime, time

# ── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Predictor",
    page_icon="🚦",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: #060810; color: #e0e0e0; }

    .hero {
        text-align: center;
        padding: 2rem 0 1rem;
    }
    .hero h1 {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00D4FF, #C77DFF, #FF6B6B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .hero p { color: #ffffff60; font-family: 'IBM Plex Mono', monospace; font-size: 0.85rem; letter-spacing: 2px; }

    .card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .section-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 3px;
        color: #00D4FF;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
    }

    div[data-testid="stSelectbox"] > div,
    div[data-testid="stNumberInput"] > div,
    div[data-testid="stTimeInput"] > div {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 8px !important;
    }

    .result-box {
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin: 0.5rem 0;
    }
    .result-volume {
        background: linear-gradient(135deg, rgba(0,212,255,0.12), rgba(0,212,255,0.04));
        border: 1px solid rgba(0,212,255,0.3);
    }
    .result-congestion {
        border: 1px solid;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 0.5rem 0;
    }
    .result-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 3px;
        margin-bottom: 0.4rem;
    }
    .result-value { font-size: 2rem; font-weight: 700; }
    .result-sub { font-size: 0.8rem; color: #ffffff60; margin-top: 0.3rem; }

    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #00D4FF22, #C77DFF22) !important;
        border: 1px solid #00D4FF60 !important;
        color: #00D4FF !important;
        font-family: 'IBM Plex Mono', monospace !important;
        letter-spacing: 2px !important;
        font-size: 0.85rem !important;
        padding: 0.75rem !important;
        border-radius: 8px !important;
        transition: all 0.2s !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #00D4FF33, #C77DFF33) !important;
        border-color: #00D4FF !important;
    }

    .tip-box {
        background: rgba(255,159,67,0.08);
        border-left: 3px solid #FF9F43;
        border-radius: 0 8px 8px 0;
        padding: 0.8rem 1rem;
        font-size: 0.85rem;
        color: #ffffff90;
        margin-top: 1rem;
    }

    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load model ──────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("traffic_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    with open("hourly_averages.pkl", "rb") as f:
        hourly_averages = pickle.load(f)
    return model, feature_columns, hourly_averages

try:
    model, feature_columns, hourly_averages = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)

# ── Helper functions ────────────────────────────────────────────────
def classify_congestion(volume):
    if volume < 2000:
        return "Low", "#00FFB3", "🟢"
    elif volume < 4000:
        return "Medium", "#FFD700", "🟡"
    else:
        return "High", "#FF6B6B", "🔴"

def build_features(dt, temp_c, rain_1h, snow_1h, clouds, weather_main, holiday, event, feature_columns):
    hour = dt.hour
    day  = dt.weekday()
    month = dt.month
    is_weekend = int(day >= 5)
    is_rush = int(hour in [7, 8, 9, 16, 17, 18])
    temp_f = temp_c * 9/5 + 32

    row = {
        "hour": hour, "day_of_week": day, "month": month,
        "is_weekend": is_weekend, "is_rush_hour": is_rush,
        "temp": temp_f, "temp_celsius": temp_c,
        "rain_1h": rain_1h, "snow_1h": snow_1h,
        "clouds_all": clouds, "holiday": int(holiday), "event": int(event),
    }

    # One-hot encode weather_main
    weather_options = ["Clear", "Clouds", "Rain", "Snow", "Mist", "Drizzle", "Thunderstorm", "Fog", "Haze"]
    for w in weather_options:
        row[f"weather_main_{w}"] = int(weather_main == w)

    # Lag & rolling features — use hourly averages as approximation
    avg_vol = hourly_averages.get(hour, 3000) if isinstance(hourly_averages, dict) else 3000
    row["traffic_volume_lag_1h"]   = avg_vol
    row["traffic_volume_lag_24h"]  = avg_vol
    row["traffic_volume_lag_168h"] = avg_vol
    row["traffic_volume_rolling_mean_3h"] = avg_vol
    row["traffic_volume_rolling_std_3h"]  = avg_vol * 0.1

    df = pd.DataFrame([row])
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    return df[feature_columns]

# ── UI ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🚦 Traffic Predictor</h1>
    <p>I-94 WESTBOUND · MINNEAPOLIS–ST. PAUL, MINNESOTA</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="
    background: rgba(0,212,255,0.06);
    border: 1px solid rgba(0,212,255,0.2);
    border-left: 3px solid #00D4FF;
    border-radius: 0 8px 8px 0;
    padding: 0.7rem 1rem;
    margin-bottom: 1rem;
    font-size: 0.82rem;
    color: #ffffff80;
    font-family: 'IBM Plex Mono', monospace;
">
    📍 <strong style="color:#00D4FF;">Dataset Region:</strong>
    Interstate 94 (I-94) Westbound &nbsp;·&nbsp;
    MN DoT ATR Station 301 &nbsp;·&nbsp;
    Between Minneapolis & St. Paul, MN, USA &nbsp;·&nbsp;
    Oct 2012 – Sep 2018
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.error(f"⚠️ Could not load model files. Make sure `traffic_model.pkl`, `feature_columns.pkl`, and `hourly_averages.pkl` are in the same folder.\n\n`{load_error}`")
    st.stop()

st.markdown("---")

# ── Input form ──────────────────────────────────────────────────────
st.markdown('<div class="section-label">📅 Date & Time</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    date_input = st.date_input("Date", value=datetime.today())
with col2:
    time_input = st.time_input("Time", value=time(8, 0))

dt = datetime.combine(date_input, time_input)

st.markdown("---")
st.markdown('<div class="section-label">🌤️ Weather Conditions</div>', unsafe_allow_html=True)

col3, col4 = st.columns(2)
with col3:
    temp_c = st.number_input("Temperature (°C)", min_value=-30.0, max_value=50.0, value=20.0, step=0.5)
    rain_1h = st.number_input("Rainfall last hour (mm)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)
with col4:
    clouds = st.slider("Cloud cover (%)", 0, 100, 20)
    snow_1h = st.number_input("Snowfall last hour (mm)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)

weather_main = st.selectbox("Weather type", ["Clear", "Clouds", "Rain", "Snow", "Mist", "Drizzle", "Thunderstorm", "Fog", "Haze"])

st.markdown("---")
st.markdown('<div class="section-label">📍 Context</div>', unsafe_allow_html=True)

col5, col6 = st.columns(2)
with col5:
    holiday = st.toggle("Public Holiday", value=False)
with col6:
    event = st.toggle("Special Event Nearby", value=False)

st.markdown("---")

# ── Predict button ──────────────────────────────────────────────────
if st.button("⚡  PREDICT TRAFFIC"):
    with st.spinner("Running model..."):
        try:
            X = build_features(dt, temp_c, rain_1h, snow_1h, clouds, weather_main, holiday, event, feature_columns)
            volume = int(model.predict(X)[0])
            volume = max(0, volume)
            level, level_color, emoji = classify_congestion(volume)

            st.markdown("---")
            st.markdown('<div class="section-label">📊 Prediction Results</div>', unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"""
                <div class="result-box result-volume">
                    <div class="result-label" style="color:#00D4FF;">TRAFFIC VOLUME</div>
                    <div class="result-value" style="color:#00D4FF;">{volume:,}</div>
                    <div class="result-sub">vehicles / hour</div>
                </div>""", unsafe_allow_html=True)

            with c2:
                st.markdown(f"""
                <div class="result-congestion" style="background: {level_color}15; border-color: {level_color}60;">
                    <div class="result-label" style="color:{level_color};">CONGESTION LEVEL</div>
                    <div class="result-value" style="color:{level_color};">{emoji} {level}</div>
                    <div class="result-sub">{"< 2,000 veh/hr" if level=="Low" else "2,000–4,000 veh/hr" if level=="Medium" else "> 4,000 veh/hr"}</div>
                </div>""", unsafe_allow_html=True)

            # Context tip
            tips = {
                "Low":    "✅ Traffic is flowing freely. Good time to travel.",
                "Medium": "⚠️ Moderate congestion expected. Allow extra 10–15 minutes.",
                "High":   "🚨 Heavy congestion. Consider delaying travel or using alternate routes.",
            }
            st.markdown(f'<div class="tip-box">{tips[level]}</div>', unsafe_allow_html=True)

            # Summary
            st.markdown("---")
            st.markdown('<div class="section-label">🕐 Prediction Summary</div>', unsafe_allow_html=True)
            summary = {
                "Date & Time": dt.strftime("%A, %d %b %Y · %I:%M %p"),
                "Location": "I-94 Westbound, Minneapolis–St. Paul, MN",
                "Temperature": f"{temp_c}°C ({temp_c*9/5+32:.1f}°F)",
                "Weather": weather_main,
                "Rain/Snow": f"{rain_1h}mm / {snow_1h}mm",
                "Cloud Cover": f"{clouds}%",
                "Holiday": "Yes" if holiday else "No",
                "Special Event": "Yes" if event else "No",
                "Rush Hour": "Yes" if dt.hour in [7,8,9,16,17,18] else "No",
                "Weekend": "Yes" if dt.weekday() >= 5 else "No",
            }
            for k, v in summary.items():
                cols = st.columns([2, 3])
                cols[0].markdown(f"<span style='color:#ffffff50;font-size:0.85rem;'>{k}</span>", unsafe_allow_html=True)
                cols[1].markdown(f"<span style='font-size:0.85rem;'>{v}</span>", unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    "<center><span style='font-size:0.7rem;color:#ffffff20;font-family:monospace;letter-spacing:2px;'>I-94 WESTBOUND · MINNEAPOLIS–ST. PAUL, MN · ML PREDICTION SYSTEM</span></center>",
    unsafe_allow_html=True
)
