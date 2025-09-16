# app.py - Streamlit app for EfficientNetV2 coffee quality classifier
import streamlit as st
from PIL import Image
import numpy as np
import io
import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

st.set_page_config(page_title="Coffee Quality Classifier", layout="centered")

st.title("☕ Coffee Bean Quality Classifier")
st.markdown(
    """
    Upload photos of coffee beans (or samples) and the app will predict whether each image
    is **Good** or **Bad** using an EfficientNetV2 model.
    """
)

# -----------------------
# App configuration
# -----------------------
st.sidebar.header("Model settings")
# Default path (change to where your model is saved, e.g. Drive path)
default_model_path = "/content/drive/MyDrive/models_effv2/effv2s_final.h5"
model_path = st.sidebar.text_input("Model .h5 path", value=default_model_path)

# Allow user to upload a model file directly (optional)
uploaded_model = st.sidebar.file_uploader("Or upload a .h5 model file", type=["h5"])
if uploaded_model is not None:
    # save temporarily to a file so Keras can load it
    tmp_model_path = os.path.join("tmp_uploaded_model.h5")
    with open(tmp_model_path, "wb") as f:
        f.write(uploaded_model.getbuffer())
    model_path = tmp_model_path

st.sidebar.write("Prediction threshold (probability >= threshold → Good)")
threshold = st.sidebar.slider("Threshold", 0.0, 1.0, 0.5, 0.01)
