import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load saved model
model = load_model('final_model.h5')

st.title('Fish Image Classifier')

uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = image.load_img(uploaded_file, target_size=(224,224))
    st.image(img, caption='Uploaded Image', use_column_width=True)

    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    prediction = model.predict(x)
    class_idx = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.write(f"Predicted Class: {list(train_generator.class_indices.keys())[class_idx]}")
    st.write(f"Confidence: {confidence:.2f}%")
