import streamlit as st
import joblib
import os
import numpy as np
import time

# --- Load model and vectorizer ---
model_path = os.path.join("models", "model.pkl")
vectorizer_path = os.path.join("models", "vectorizer.pkl")

st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("📰 Fake News Detector")

if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
    st.error("Model or vectorizer not found. Please run train.py first.")
else:
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    news_input = st.text_area("Paste a news article or paragraph below:", height=200)

    if st.button("Check Authenticity"):
        if news_input.strip() == "":
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing news content..."):
                # Simulate progress bar
                progress_placeholder = st.empty()
                for i in range(0, 101, 10):
                    progress_placeholder.progress(i)
                    time.sleep(0.05)  # <-- fixed here

                # Prediction
                input_tfidf = vectorizer.transform([news_input])
                prediction = model.predict(input_tfidf)[0]
                proba = model.predict_proba(input_tfidf)[0]
                confidence = max(proba)

                # Show result
                st.subheader("🧠 Prediction Result")
                if prediction == "REAL":
                    st.success(f"✅ REAL NEWS (Confidence: {confidence:.2f})")
                else:
                    st.error(f"❌ FAKE NEWS (Confidence: {confidence:.2f})")

                st.progress(int(confidence * 100))

                # --- Explainability ---
                st.subheader("🔍 Why this prediction?")
                feature_names = vectorizer.get_feature_names_out()
                top_indices = input_tfidf[0].nonzero()[1]
                top_words = [feature_names[i] for i in top_indices]
                st.write("The model focused on these keywords:")
                st.code(", ".join(top_words[:15]), language="text")