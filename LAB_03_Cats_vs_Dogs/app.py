import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from pathlib import Path

st.set_page_config(page_title="Cat vs Dog Classifier", layout="centered")
st.title("Cat vs Dog Image Classifier")
model_path = Path(__file__).resolve().parent / "model_EfficientNetB0.keras"
if not model_path.exists():
    st.info("Run python train.py first to generate the trained model.")
    st.stop()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(model_path)

model = load_model()
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)
    x = np.array(img.resize((128, 128)))[None, ...].astype("float32")
    p = float(model.predict(x, verbose=0).ravel()[0])
    label = "Dog" if p >= 0.5 else "Cat"
    conf = p if p >= 0.5 else 1 - p
    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {conf * 100:.2f}%")
