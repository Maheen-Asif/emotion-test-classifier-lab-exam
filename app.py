import json
from pathlib import Path
import re
import joblib
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
VEC_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
INFO_PATH = MODELS_DIR / "model_info.json"

STOP_WORDS = set(ENGLISH_STOP_WORDS)

def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"(https?://\S+|www\.\S+|<.*?>)", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join([t for t in text.split() if t not in STOP_WORDS and len(t) > 2])

st.set_page_config(page_title="NLP Emotion Classifier", page_icon="🧠")
st.title("🧠 Multiclass Text / Emotion Classifier")

missing = [p.name for p in [MODEL_PATH, VEC_PATH] if not p.exists()]
if missing:
    st.error(f"Missing files in models/: {missing}")
    st.stop()

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)

classes = None
if INFO_PATH.exists():
    with open(INFO_PATH) as f:
        classes = json.load(f).get("classes")

text = st.text_area("Enter text to classify:", "I am so thrilled and grateful for this amazing promotion!")
if st.button("Predict"):
    cleaned = preprocess_text(text)
    pred = model.predict(vectorizer.transform([cleaned]))[0]
    st.success(f"Predicted Category: **{pred}**")
    if classes:
        st.caption(f"Classes: {classes}")
