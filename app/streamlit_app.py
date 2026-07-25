"""
app/streamlit_app.py
=====================
Streamlit frontend for the Plant Disease Detector.

Run locally:
    streamlit run app/streamlit_app.py

By default it talks to the FastAPI service at http://localhost:8000. Set the
API_URL environment variable to point elsewhere (e.g. the Docker service name).
"""

import base64
import io
import os

import requests
import streamlit as st
from PIL import Image

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Plant Disease Detector", page_icon="leaf", layout="centered")

st.title("Plant Disease Detector")
st.caption("EfficientNetB3 + Grad-CAM, trained on the PlantVillage dataset (38 classes).")

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value=API_URL)
    show_gradcam = st.checkbox("Show Grad-CAM explanation", value=True)
    top_k = st.slider("Top-K predictions", min_value=1, max_value=10, value=3)

    st.divider()
    try:
        health = requests.get(f"{api_url}/health", timeout=3).json()
        if health.get("model_loaded"):
            st.success("API connected, model loaded.")
        else:
            st.warning("API connected, but no model loaded yet. Train the model first.")
    except requests.exceptions.RequestException:
        st.error(f"Cannot reach API at {api_url}. Is `uvicorn api.main:app` running?")

uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Analyze", type="primary"):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)

        with st.spinner("Running inference..."):
            try:
                files = {"file": ("image.png", buf, "image/png")}
                resp = requests.post(f"{api_url}/predict", files=files,
                                      params={"top_k": top_k}, timeout=30)
                resp.raise_for_status()
                predictions = resp.json()["predictions"]
            except requests.exceptions.RequestException as e:
                st.error(f"Prediction failed: {e}")
                predictions = None

        if predictions:
            st.subheader("Predictions")
            for p in predictions:
                st.write(f"**{p['class_name']}** — {p['confidence']:.1%}")
                st.progress(min(p["confidence"], 1.0))

            if show_gradcam:
                with st.spinner("Generating Grad-CAM..."):
                    buf.seek(0)
                    try:
                        files = {"file": ("image.png", buf, "image/png")}
                        gc_resp = requests.post(f"{api_url}/predict/gradcam",
                                                 files=files, timeout=30)
                        gc_resp.raise_for_status()
                        gc_data = gc_resp.json()
                        gradcam_bytes = base64.b64decode(gc_data["gradcam_image_base64"])
                        gradcam_img = Image.open(io.BytesIO(gradcam_bytes))

                        st.subheader("Grad-CAM Explanation")
                        st.image(
                            gradcam_img,
                            caption=f"Model attention — predicted "
                                    f"'{gc_data['predicted_class']}' "
                                    f"({gc_data['confidence']:.1%})",
                            use_container_width=True,
                        )
                    except requests.exceptions.RequestException as e:
                        st.error(f"Grad-CAM generation failed: {e}")
else:
    st.info("Upload a plant leaf image to get started.")
