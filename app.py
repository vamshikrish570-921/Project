import streamlit as st
from deepface import DeepFace
from PIL import Image
import numpy as np
import cv2
import tempfile
import time
import os
import matplotlib.pyplot as plt

# -------------------- Streamlit Setup --------------------
st.set_page_config(page_title="Live Facial Analysis", layout="centered")
st.title("🎥 Real-Time Facial Emotion, Age & Gender Detector")
st.write("Click the checkbox below to start live webcam analysis using DeepFace.")

# -------------------- Preload DeepFace Models --------------------
@st.cache_resource
def load_models():
    # Warm-up DeepFace models once to cache them in memory
    DeepFace.analyze(
        img_path=np.zeros((224, 224, 3), dtype=np.uint8),
        actions=['emotion', 'age', 'gender'],
        enforce_detection=False
    )
    return True

st.info("⌛ Loading DeepFace models... please wait a few seconds.")
load_models()
st.success("✅ DeepFace models loaded and ready!")

# -------------------- Webcam Interface --------------------
run = st.checkbox("Start Webcam")
FRAME_WINDOW = st.image([])

if run:
    camera = cv2.VideoCapture(0)
    st.info("📸 Camera started... analyzing every few frames for speed 🚀")

    frame_count = 0
    last_result = None

    while run:
        ret, frame = camera.read()
        if not ret:
            st.error("Unable to access the camera.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_count += 1

        # Analyze every 5th frame for faster performance
        if frame_count % 5 == 0:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
                cv2.imwrite(temp_file.name, rgb_frame)
                image_path = temp_file.name

            try:
                result = DeepFace.analyze(
                    img_path=image_path,
                    actions=['emotion', 'age', 'gender'],
                    enforce_detection=False
                )

                if isinstance(result, list):
                    result = result[0]

                last_result = result
                os.remove(image_path)

            except Exception as e:
                print("DeepFace Error:", e)

        if last_result:
            # Extract data
            emotion = last_result.get('dominant_emotion', 'N/A')
            gender = last_result.get('dominant_gender', 'N/A')
            age = int(last_result.get('age', 0))

            # Draw text on video frame
            text = f"{emotion}, {gender}, {age} yrs"
            cv2.putText(rgb_frame, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2, cv2.LINE_AA)

            # Display emotion probabilities as a bar chart
            emotions = last_result.get('emotion', {})
            if emotions:
                fig, ax = plt.subplots(figsize=(4, 2))
                ax.bar(emotions.keys(), emotions.values(), color='skyblue')
                ax.set_title('Emotion Probabilities')
                ax.set_xticklabels(emotions.keys(), rotation=45)
                st.pyplot(fig)
                plt.close(fig)

        FRAME_WINDOW.image(rgb_frame, channels="RGB")

        # Small delay for smoother Streamlit rendering
        time.sleep(0.3)

    camera.release()
    st.success("✅ Camera stopped.")
else:
    st.write("☑️ Click the checkbox above to start live facial analysis.")
