"""Streamlit web app for spam detection."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from src.predict import SpamPredictor, predict_message

st.set_page_config(
    page_title="Spam Detection System",
    page_icon="📧",
    layout="centered",
)

st.title("📧 SMS / Email Spam Detection")
st.markdown(
    "Classical ML pipeline: **TF-IDF** + **Logistic Regression** / **Naive Bayes**. "
    "Enter a message below to classify it as **Spam** or **Not Spam**."
)

@st.cache_resource
def load_predictor():
    try:
        return SpamPredictor()
    except FileNotFoundError:
        return None

predictor = load_predictor()

if predictor is None:
    st.error(
        "No trained model found. Run `python train.py` first, "
        f"then restart this app. Expected model at: `{config.BEST_MODEL_PATH}`"
    )
    st.stop()

message = st.text_area(
    "Message",
    placeholder="Type or paste an SMS/email message here...",
    height=150,
)

col1, col2 = st.columns(2)
with col1:
    predict_btn = st.button("Classify", type="primary", use_container_width=True)
with col2:
    example = st.selectbox(
        "Try an example",
        [
            "",
            "WINNER!! You have been selected for a $1000 prize!",
            "Can you pick up milk on your way home?",
            "URGENT: Your bank account has been compromised.",
            "Let's meet for coffee tomorrow at 10.",
        ],
    )

if example and not message:
    message = example

if predict_btn and message.strip():
    result = predict_message(message.strip())
    is_spam = result["label"] == config.DISPLAY_SPAM

    if is_spam:
        st.error(f"**{result['label']}** — confidence: {result['confidence']:.1%}")
    else:
        st.success(f"**{result['label']}** — confidence: {result['confidence']:.1%}")

    st.progress(min(result["confidence"], 1.0))
    with st.expander("Details"):
        st.json(result)

elif predict_btn:
    st.warning("Please enter a message.")

with st.sidebar:
    st.header("About")
    st.markdown(
        """
        **Pipeline**
        1. Lowercase & clean text
        2. Tokenize, remove stopwords, lemmatize
        3. TF-IDF vectorization
        4. ML classifier

        **Metrics** (after training): see `artifacts/model_comparison.csv`
        """
    )
    if config.METRICS_PATH.exists():
        import pandas as pd
        st.subheader("Model comparison")
        st.dataframe(pd.read_csv(config.METRICS_PATH), use_container_width=True)
