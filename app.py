import streamlit as st
import pickle
import numpy as np

# Page setup
st.set_page_config(page_title="Mobile Price Classifier", layout="centered")

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Title
st.title("📱 Mobile Price Range Classifier")
st.write("Enter mobile specifications to predict price category")

# Inputs (same as your Flask features)
col1, col2 = st.columns(2)

with col1:
    battery = st.number_input("🔋 Battery Power", min_value=0)
    px_height = st.number_input("📏 Screen Height", min_value=0)
    memory = st.number_input("💾 Internal Memory", min_value=0)

with col2:
    ram = st.number_input("⚡ RAM", min_value=0)
    px_width = st.number_input("📱 Screen Width", min_value=0)

# Button
if st.button("🔍 Predict Price Range"):
    try:
        # Same feature order as your Flask code
        features = np.array([[
            float(battery),
            float(ram),
            float(px_height),
            float(px_width),
            float(memory)
        ]])

        prediction = int(model.predict(features)[0])

        # Probabilities (same logic as Flask)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
        else:
            probs = [0.05, 0.05, 0.05, 0.05]
            probs[prediction] = 0.85

        confidence = float(probs[prediction])

        labels = ["🟢 Low", "🟡 Medium", "🟠 High", "🔴 Very High"]

        # Output
        st.success(f"📊 Predicted Price Range: {labels[prediction]}")
        st.info(f"Confidence: {round(confidence * 100, 2)}%")

    except Exception as e:
        st.error(f"Error: {str(e)}")