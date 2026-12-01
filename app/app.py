import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------- Page and model setup ----------------------------
st.set_page_config(
    page_title="QuakeSense AI | Earthquake Risk Dashboard",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(HERE, "..", "models"))
if not os.path.exists(os.path.join(MODEL_DIR, "magnitude_model.pkl")):
    MODEL_DIR = os.path.join(HERE, "models")

@st.cache_resource(show_spinner="Loading earthquake prediction models…")
def load_models(model_dir):
    magnitude_model = joblib.load(os.path.join(model_dir, "magnitude_model.pkl"))
    risk_model = joblib.load(os.path.join(model_dir, "risk_model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))
    return magnitude_model, risk_model, scaler, label_encoder

reg, clf, scaler, label_encoder = load_models(MODEL_DIR)

# ---------------------------- Visual styling ----------------------------
st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#07111f; --panel:#0d1b2b; --panel2:#102338; --line:#20384e; --muted:#91a7bc; --text:#e8f1fa; --cyan:#38d9c4; --blue:#60a5fa; }
html, body, [class*="css"] { font-family:'Manrope', sans-serif; }
.stApp { background: radial-gradient(ellipse at 12% 0%, #12314a 0%, #07111f 38%, #060d18 100%); color:var(--text); }
[data-testid="stHeader"] { background:rgba(7,17,31,.75); }
.block-container { padding-top:1.7rem; padding-bottom:2.5rem; max-width:1450px; }
section[data-testid="stSidebar"] { background:#091726; border-right:1px solid #20384e; }
section[data-testid="stSidebar"] * { color:#e8f1fa; }
.hero { border:1px solid #23465b; border-radius:22px; padding:28px 30px; background:linear-gradient(120deg,rgba(16,43,64,.96),rgba(10,26,43,.92)); box-shadow:0 14px 50px rgba(0,0,0,.18); position:relative; overflow:hidden; }
.hero:after { content:' '; position:absolute; width:250px; height:250px; right:-65px; top:-120px; border:1px solid rgba(56,217,196,.22); border-radius:50%; box-shadow:0 0 0 28px rgba(56,217,196,.035),0 0 0 58px rgba(56,217,196,.025); }
.eyebrow { font-family:'DM Mono',monospace; font-size:.72rem; letter-spacing:.16em; text-transform:uppercase; color:#38d9c4; margin-bottom:10px; }
.hero h1 { font-size:clamp(1.7rem,3vw,2.65rem); line-height:1.13; margin:0 0 10px 0; font-weight:800; color:#f2f8ff; }
.hero p { color:#a8bfd2; max-width:750px; margin:0; font-size:.98rem; line-height:1.65; }
.status-pill { display:inline-block; border:1px solid #27685f; background:rgba(56,217,196,.09); color:#65ead8; border-radius:999px; padding:6px 10px; font: .72rem 'DM Mono',monospace; margin-top:18px; }
.section-label { color:#a7bbce; text-transform:uppercase; letter-spacing:.12em; font: .72rem 'DM Mono',monospace; margin:20px 0 10px; }
.metric-card { background:linear-gradient(145deg,#10243a,#0b1a2a); border:1px solid #244058; border-radius:16px; padding:18px 20px; min-height:126px; }
.metric-label { color:#93aabe; font: .72rem 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.08em; }
.metric-value { color:#f3f8ff; font-size:1.85rem; font-weight:800; margin-top:10px; line-height:1.1; }
.metric-note { color:#7e9ab0; font-size:.78rem; margin-top:8px; }
.panel { background:rgba(13,27,43,.88); border:1px solid #20384e; border-radius:18px; padding:20px 22px; }
.panel h3 { margin:0 0 5px 0; color:#edf5fc; font-size:1.05rem; }
.panel-sub { color:#91a7bc; font-size:.83rem; margin-bottom:14px; }
.risk-high { border:1px solid #8b3949; background:rgba(239,68,68,.12); color:#ff9aa7; border-radius:14px; padding:16px 18px; }
.risk-medium { border:1px solid #8a6830; background:rgba(245,158,11,.10); color:#ffd27b; border-radius:14px; padding:16px 18px; }
.risk-low { border:1px solid #236b5d; background:rgba(16,185,129,.10); color:#6ee7c2; border-radius:14px; padding:16px 18px; }
.risk-title { font: .72rem 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.12em; opacity:.9; }
.risk-value { font-size:1.65rem; font-weight:800; margin-top:5px; }
div.stButton > button[kind="primary"] { background:linear-gradient(90deg,#20bfae,#38d9c4); color:#04131c; border:0; border-radius:11px; font-weight:800; min-height:3rem; box-shadow:0 6px 20px rgba(32,191,174,.14); }
div.stButton > button[kind="primary"]:hover { background:#65ead8; color:#04131c; border:0; }
.stTextInput input, .stNumberInput input, div[data-baseweb="select"] > div { background:#0b1a2a !important; }
[data-testid="stMetric"] { background:#10243a; padding:15px; border:1px solid #244058; border-radius:14px; }
hr { border-color:#20384e; }
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------- Sidebar inputs ----------------------------
with st.sidebar:
    st.markdown("<div class='eyebrow'>QUAKESENSE / CONTROL PANEL</div>", unsafe_allow_html=True)
    st.markdown("### 🌐 Event parameters")
    st.caption("Enter a geographic point and estimated depth to run the model.")
    with st.form("prediction_form"):
        latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=11.75, step=0.01, format="%.4f")
        longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=75.50, step=0.01, format="%.4f")
        depth = st.slider("Depth (km)", min_value=0.0, max_value=700.0, value=10.0, step=1.0)
        run_prediction = st.form_submit_button("Run risk assessment", type="primary", use_container_width=True)
    st.markdown("---")
    st.markdown("<div class='section-label'>MODEL STATUS</div>", unsafe_allow_html=True)
    st.markdown("🟢 **Magnitude model** · Loaded")
    st.markdown("🟢 **Risk classifier** · Loaded")
    st.markdown("🟢 **Feature scaler** · Loaded")
    st.caption("Educational model only. This dashboard cannot predict when an earthquake will occur.")

# ---------------------------- Header ----------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">EARTH SCIENCE / MACHINE LEARNING</div>
  <h1>Earthquake Intelligence Dashboard</h1>
  <p>Estimate earthquake magnitude and categorize relative risk from a location's latitude, longitude and depth. Explore model outputs in one clear operational view.</p>
  <span class="status-pill">● PREDICTION SYSTEM READY</span>
</div>
""", unsafe_allow_html=True)

st.markdown("<div class='section-label'>ASSESSMENT OVERVIEW</div>", unsafe_allow_html=True)

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if run_prediction:
    try:
        features = pd.DataFrame([[latitude, longitude, depth]], columns=["latitude", "longitude", "depth"])
        scaled_features = scaler.transform(features)
        magnitude = float(reg.predict(scaled_features)[0])
        encoded_risk = clf.predict(scaled_features)
        risk = str(label_encoder.inverse_transform(encoded_risk)[0])
        probabilities = clf.predict_proba(scaled_features)[0]
        classes = label_encoder.inverse_transform(clf.classes_)
        prob_df = pd.DataFrame({"Risk class": classes, "Probability": probabilities})
        prob_df["Probability (%)"] = prob_df["Probability"] * 100
        st.session_state.prediction = {
            "magnitude": magnitude,
            "risk": risk,
            "latitude": latitude,
            "longitude": longitude,
            "depth": depth,
            "probabilities": prob_df,
        }
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")

result = st.session_state.prediction
if result is None:
    st.info("Set the parameters in the left panel, then select **Run risk assessment** to view the model output.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("<div class='metric-card'><div class='metric-label'>INPUT / 01</div><div class='metric-value'>Location</div><div class='metric-note'>Latitude and longitude</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='metric-card'><div class='metric-label'>INPUT / 02</div><div class='metric-value'>Depth</div><div class='metric-note'>Depth in kilometres</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown("<div class='metric-card'><div class='metric-label'>OUTPUT / 03</div><div class='metric-value'>Risk profile</div><div class='metric-note'>Magnitude estimate and risk class</div></div>", unsafe_allow_html=True)
else:
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>ESTIMATED MAGNITUDE</div><div class='metric-value'>{result['magnitude']:.2f}</div><div class='metric-note'>Model regression output</div></div>", unsafe_allow_html=True)
    with m2:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>CLASSIFIED RISK</div><div class='metric-value'>{result['risk']}</div><div class='metric-note'>Model classification output</div></div>", unsafe_allow_html=True)
    with m3:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>DEPTH</div><div class='metric-value'>{result['depth']:.1f}<span style='font-size:.9rem;color:#91a7bc'> km</span></div><div class='metric-note'>Input parameter</div></div>", unsafe_allow_html=True)
    with m4:
        st.markdown(f"<div class='metric-card'><div class='metric-label'>COORDINATES</div><div class='metric-value' style='font-size:1.2rem'>{result['latitude']:.2f}, {result['longitude']:.2f}</div><div class='metric-note'>Latitude / longitude</div></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-label'>MODEL OUTPUTS</div>", unsafe_allow_html=True)
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        if result["risk"].lower() == "high":
            cls = "risk-high"
            desc = "The classifier assigned the High category. Treat this as a model output, not an official warning."
        elif result["risk"].lower() == "medium":
            cls = "risk-medium"
            desc = "The classifier assigned the Medium category. Treat this as a model output, not an official warning."
        else:
            cls = "risk-low"
            desc = "The classifier assigned the Low category. Low does not mean zero seismic risk."
        st.markdown(f"<div class='{cls}'><div class='risk-title'>Risk classification</div><div class='risk-value'>{result['risk']} risk</div><div style='font-size:.85rem;margin-top:7px;line-height:1.5'>{desc}</div></div>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='panel'><h3>📍 Assessed location</h3><div class='panel-sub'>Map marker represents the coordinates entered in the control panel.</div></div>", unsafe_allow_html=True)
        map_df = pd.DataFrame({"lat": [result["latitude"]], "lon": [result["longitude"]]})
        st.map(map_df, latitude="lat", longitude="lon", size=180)