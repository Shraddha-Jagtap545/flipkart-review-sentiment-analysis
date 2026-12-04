import joblib
import streamlit as st
from pathlib import Path

from utils import clean_text

MODEL_PATH = Path("models/sentiment_model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Flipkart Review Sentiment Analyzer")
st.caption("TF-IDF + Logistic Regression trained on Flipkart product reviews")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()

model = load_model()
review = st.text_area("Enter a product review", height=150)

if st.button("Predict sentiment"):
    if not clean_text(review):
        st.warning("Please enter a review first.")
    else:
        cleaned = clean_text(review)
        proba = model.predict_proba([cleaned])[0]
        label = "Positive 😊" if proba[1] >= 0.5 else "Negative 😞"
        st.subheader(label)
        st.progress(float(proba[1]), text=f"Positive probability: {proba[1]:.0%}")
