
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="Smart Crop Disease Detection",
    page_icon="🌱"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "crop_disease_model.keras"
    )

model = load_model()

with open("class_names.json", "r") as f:
    class_names = json.load(f)

st.title("🌱 Smart Crop Disease Detection")

st.write(
    "Upload a tomato leaf image to detect its disease "
    "using our custom CNN model."
)

uploaded_file = st.file_uploader(
    "Upload Tomato Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Leaf Image")

    if st.button("Detect Disease"):

        image = image.resize((128, 128))

        image_array = np.array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(
            image_array, verbose=0
        )[0]

        index = int(np.argmax(predictions))

        st.success("Prediction Completed!")

        st.subheader("Predicted Disease")
        st.write(class_names[index])

        st.metric(
            "Model Score",
            f"{predictions[index] * 100:.2f}%"
        )

        st.subheader("Top 3 Predictions")

        top_indices = np.argsort(predictions)[::-1][:3]

        for i in top_indices:
            st.write(
                f"{class_names[i]}: "
                f"{predictions[i] * 100:.2f}%"
            )

        st.info(
            "This model supports 10 tomato categories. "
            "Results are experimental and do not replace "
            "expert agricultural diagnosis."
        )
