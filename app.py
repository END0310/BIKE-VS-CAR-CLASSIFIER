from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array


IMG_SIZE = (224, 224)
CLASS_LABELS = ["Bike", "Car"]
MODEL_PATHS = [Path("best_model.keras"), Path("best_model.h5")]


@st.cache_resource
def load_prediction_model():
    for model_path in MODEL_PATHS:
        if model_path.exists():
            return load_model(model_path), model_path
    return None, None


def prepare_image(image):
    image = image.convert("RGB").resize(IMG_SIZE)
    image_array = img_to_array(image) / 255.0
    return np.expand_dims(image_array, axis=0), image


def predict_image(model, image_array):
    prediction = model.predict(image_array, verbose=0)[0]

    if prediction.size == 1:
        car_probability = float(prediction[0])
        class_index = 1 if car_probability >= 0.5 else 0
        confidence = car_probability if class_index == 1 else 1 - car_probability
        probabilities = {"Bike": 1 - car_probability, "Car": car_probability}
    else:
        class_index = int(np.argmax(prediction))
        confidence = float(prediction[class_index])
        probabilities = {
            CLASS_LABELS[index]: float(probability)
            for index, probability in enumerate(prediction[: len(CLASS_LABELS)])
        }

    return CLASS_LABELS[class_index], confidence, probabilities


st.set_page_config(page_title="Car vs Bike Classifier", layout="centered")

st.title("Car vs Bike Classifier")
st.write("Upload gambar mobil atau motor untuk mencoba model klasifikasi.")

model, model_path = load_prediction_model()

if model is None:
    st.error("Model belum ditemukan. Simpan model hasil training sebagai `best_model.keras` atau `best_model.h5` di folder yang sama dengan `app.py`.")
    st.info("Jalankan notebook sampai cell training selesai. Notebook sudah disesuaikan untuk menyimpan model ke `best_model.keras`.")
    st.stop()

st.success(f"Model aktif: `{model_path}`")

uploaded_file = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image_array, preview_image = prepare_image(image)

    st.image(preview_image, caption="Gambar yang diuji", use_container_width=True)

    predicted_class, confidence, probabilities = predict_image(model, image_array)

    st.subheader(f"Prediksi: {predicted_class}")
    st.metric("Confidence", f"{confidence * 100:.2f}%")

    st.write("Probabilitas")
    st.bar_chart(probabilities)
else:
    st.warning("Upload gambar terlebih dahulu untuk mulai prediksi.")
