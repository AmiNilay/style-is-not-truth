import streamlit as st
import torch
import joblib
import os
import numpy as np
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# --- Paths ---
model_dir = "models"
tokenizer_path = model_dir
label_encoder_path = os.path.join(model_dir, "label_encoder.pkl")

st.set_page_config(page_title="Fake News Detector (BERT)", layout="centered")
st.title("📰 Fake News Detector (DistilBERT)")

# --- Load model, tokenizer, and label encoder ---
if not os.path.exists(model_dir) or not os.path.exists(label_encoder_path):
    st.error("Model files not found. Please run train_bert.py first.")
else:
    tokenizer = DistilBertTokenizer.from_pretrained(tokenizer_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir)
    label_encoder = joblib.load(label_encoder_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # --- UI ---
    news_input = st.text_area("Paste a news article or paragraph below:", height=200)

    if st.button("Check Authenticity"):
        if news_input.strip() == "":
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing with DistilBERT..."):
                # Tokenize input
                inputs = tokenizer(
                    news_input,
                    truncation=True,
                    padding="max_length",
                    max_length=512,
                    return_tensors="pt"
                )

                input_ids = inputs["input_ids"].to(device)
                attention_mask = inputs["attention_mask"].to(device)

                # Prediction
                with torch.no_grad():
                    outputs = model(input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

                pred_idx = np.argmax(probs)
                pred_label = label_encoder.inverse_transform([pred_idx])[0]
                confidence = probs[pred_idx]

                # --- Display result ---
                st.subheader("🧠 Prediction Result")
                if pred_label.upper() == "REAL":
                    st.success(f"✅ REAL NEWS (Confidence: {confidence:.2f})")
                else:
                    st.error(f"❌ FAKE NEWS (Confidence: {confidence:.2f})")

                st.progress(int(confidence * 100))

                # --- Show probability distribution ---
                st.subheader("📊 Confidence Distribution")
                for i, label in enumerate(label_encoder.classes_):
                    st.write(f"{label}: {probs[i]:.2f}")