import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import pandas as pd
import base64
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Blood Group Detection AI",
    page_icon="🩸",
    layout="wide"
)

# ---------------- BACKGROUND IMAGE ----------------
def set_bg(path):
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(f"""
    <style>
    .stApp {{
        background: url("data:image/png;base64,{encoded}") center / cover fixed no-repeat;
    }}
    </style>
    """, unsafe_allow_html=True)

set_bg(r"C:\Users\reddy\Downloads\Blood Group Data\Blood Group Data\background_image.png")

# ---------------- STARTUP UI CSS ----------------
st.markdown("""
<style>

/* Remove Streamlit clutter */
#MainMenu, footer, header {visibility: hidden;}

/* Animations */
@keyframes fadeUp {
    from {opacity:0; transform: translateY(20px);}
    to {opacity:1; transform: translateY(0);}
}

/* Hero card */
.hero {
    max-width: 1100px;
    margin: 80px auto;
    padding: 70px 60px;
    border-radius: 28px;
    background: linear-gradient(
        135deg,
        rgba(15,23,42,0.9),
        rgba(2,132,199,0.75)
    );
    backdrop-filter: blur(18px);
    box-shadow: 0 40px 90px rgba(0,0,0,0.6);
    text-align: center;
    color: white;
    animation: fadeUp 0.8s ease;
}

/* BIGGER TITLES */
.hero h1 {
    font-size: 64px;
    font-weight: 800;
    margin-bottom: 10px;
}
.hero h3 {
    font-size: 48px;
    font-weight: 400;
    opacity: 0.95;
}
.hero p {
    font-size: 38px;
    opacity: 0.9;
    margin-bottom: 40px;
}

/* Upload box */
.upload-box {
    width: 100%;
    max-width: 720px;
    margin: 0 auto;
    padding: 30px;
    border-radius: 20px;
    background: rgba(255,255,255,0.15);
    border: 2px dashed rgba(255,255,255,0.45);
}

/* Hide helper text only */
[data-testid="stFileUploader"] small {
    display: none !important;
}

/* Prediction text under image */
.pred-text {
    font-size: 42px;
    font-weight: 700;
    margin-top: 8px;
    text-align: center;
    color: #e0f2fe;
}

.conf-text {
    font-size: 36px;
    text-align: center;
    opacity: 0.9;
    color: #bae6fd;
}

/* Result badge */
.result-badge {
    margin-top: 35px;
    display: inline-block;
    padding: 18px 40px;
    border-radius: 999px;
    background: linear-gradient(135deg, #22d3ee, #38bdf8);
    color: #020617;
    font-size: 46px;
    font-weight: 800;
    box-shadow: 0 15px 35px rgba(56,189,248,0.6);
    animation: fadeUp 0.6s ease;
}

/* Results table */
.results {
    max-width: 1100px;
    margin: 50px auto 80px auto;
    padding: 40px;
    background: rgba(255,255,255,0.97);
    border-radius: 26px;
    box-shadow: 0 30px 80px rgba(0,0,0,0.25);
    animation: fadeUp 0.8s ease;
}

.section-title {
    font-size: 48px;
    font-weight: 700;
    margin-bottom: 20px;
    color: #020617;
}

/* Images */
img {
    border-radius: 14px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = load_model("blood_group_fingerprint_model.h5")
classes = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']

# ---------------- SESSION STATE ----------------
if "files" not in st.session_state:
    st.session_state.files = []

# ---------------- HERO ----------------
st.markdown("""
<div class="hero">
    <h1>Blood Group Detection</h1>
    <h3>Using Fingerprint</h3>
    <p>AI-powered blood group prediction from fingerprint patterns</p>

</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Upload fingerprints",
    type=["bmp", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
    label_visibility="collapsed"
)

if uploaded:
    st.session_state.files = uploaded

if st.session_state.files:
    st.markdown(
        f"<p style='margin-top:12px;font-size:48px;'>✅ {len(st.session_state.files)} fingerprint(s) uploaded</p>",
        unsafe_allow_html=True
    )

st.markdown("</div>", unsafe_allow_html=True)

results = []

# ---------------- PREVIEW + PREDICTION ----------------
if st.session_state.files:
    progress = st.progress(0)
    status = st.empty()

    cols = st.columns(min(len(st.session_state.files), 4))

    for i, f in enumerate(st.session_state.files):
        status.text(f"Analyzing {f.name}...")
        time.sleep(0.25)

        img = load_img(f, target_size=(128,128))

        arr = img_to_array(img)
        arr = np.expand_dims(arr, axis=0) / 255.0

        pred = model.predict(arr)
        idx = np.argmax(pred)
        bg = classes[idx]
        conf = pred[0][idx] * 100

        with cols[i % 4]:
            st.image(img, use_container_width=True)
            st.markdown(f"<div class='pred-text'>🩸 {bg}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='conf-text'>Confidence: {conf:.2f}%</div>", unsafe_allow_html=True)

        results.append({
            "Image": f.name,
            "Blood Group": bg,
            "Confidence (%)": round(conf,2)
        })

        progress.progress((i + 1) / len(st.session_state.files))

    status.empty()
    progress.empty()

    df = pd.DataFrame(results)
    common = df["Blood Group"].mode()[0]

    st.markdown(
        f"<div class='result-badge'>🩸 Most Detected Blood Group: {common}</div>",
        unsafe_allow_html=True
    )

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- RESULTS TABLE ----------------
if results:
    st.markdown("""
    <div class="results">
        <div class="section-title">Prediction Results</div>
    """, unsafe_allow_html=True)

    st.dataframe(df, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)
