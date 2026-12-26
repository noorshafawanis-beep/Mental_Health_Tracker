import re

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mental Health Text Classifier")

# Token pattern used by the vectoriser in the notebook (see workaround below)
TOKEN_PATTERN = r"[a-zA-Z0-9]{2,}"


@st.cache_resource
def load_artifacts():
    """Load the fitted vectoriser and the tuned Logistic Regression model once."""
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    model = joblib.load("lr_model.joblib")

    # Workaround: an NLTK RegexpTokenizer saved inside the vectoriser can fail
    # to run if library versions differ between the notebook and this app
    # ("ValueError: timeout not float or None"). Replace it with a plain
    # re-based tokenizer using the same pattern. The pattern MUST match the
    # one in your notebook, e.g. RegexpTokenizer(r'[a-zA-Z0-9]{2,}').
    if getattr(vectorizer, "tokenizer", None) is not None:
        vectorizer.tokenizer = re.compile(TOKEN_PATTERN).findall
    return vectorizer, model


def clean_text(text):
    """IMPORTANT: this must match the cleaning used when the model was trained."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # remove URLs
    text = re.sub(r"\s+", " ", text).strip()        # collapse extra whitespace
    return text


vectorizer, model = load_artifacts()

st.title("Mental Health Text Classifier")
st.caption("CT052-3-M-NLP: supervised text classification demo. "
           "Model: tuned Logistic Regression (7 classes). Created by NSS")

st.warning(
    "This is a classroom demonstration of text classification. It is not a "
    "diagnostic or safety tool and must not be used to assess any person. "
    "If you or someone you know is struggling, please contact a local "
    "support service or a health professional."
)

user_text = st.text_area("Enter a statement:", height=150,
                         placeholder="Type or paste some text here...")

if st.button("Predict"):
    if not user_text.strip():
        st.error("Please enter some text first.")
    else:
        cleaned = clean_text(user_text)
        if len(cleaned.split()) < 5:
            st.info("Very short texts give unreliable predictions. "
                    "Try a longer statement.")

        features = vectorizer.transform([cleaned])
        prediction = model.predict(features)[0]
        probs = pd.Series(model.predict_proba(features)[0],
                          index=model.classes_, name="Probability")

        st.subheader(f"Predicted class: {prediction}")
        st.write(f"Model confidence in this class: **{probs.max():.0%}**")
        if probs.max() < 0.5:
            st.info("The model is not very confident. Several classes have "
                    "similar probabilities, so treat this prediction with caution.")

        st.bar_chart(probs.sort_values(ascending=False))
        st.caption("Probability the model assigns to each class (they add up to 100%).")
