# app_streamlit.py
import streamlit as st
import cv2
import numpy as np
from mtcnn import MTCNN
import tempfile
import time
from PIL import Image

# ----------------------------
# Initialize MTCNN detector
# ----------------------------
detector = MTCNN()

# Dummy deepfake detection function
def detect_fake(face_img):
    return float(np.random.rand())

# ----------------------------
# Helper function to annotate face
# ----------------------------
def annotate_face(frame, face, fake_prob):
    x, y, w, h = face['box']
    label = f"Fake: {fake_prob:.2f}" if fake_prob > 0.5 else f"Real: {1-fake_prob:.2f}"
    color = (0, 0, 255) if fake_prob > 0.5 else (0, 255, 0)
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return {"bbox": [x, y, w, h], "fake_probability": round(fake_prob, 2)}

# ----------------------------
# Image processing
# ----------------------------
def process_image(file_path):
    image = cv2.imread(file_path)
    faces = detector.detect_faces(image)
    results = []
    for face in faces:
        x, y, w, h = face['box']
        face_img = image[y:y+h, x:x+w]
        fake_prob = detect_fake(face_img)
        result = annotate_face(image, face, fake_prob)
        results.append(result)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image_rgb, results

# ----------------------------
# Video processing
# ----------------------------
def process_video(file_path):
    cap = cv2.VideoCapture(file_path)
    temp_output = tempfile.NamedTemporaryFile(delete=False, suffix=".avi")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(temp_output.name, fourcc, 20.0,
                          (int(cap.get(3)), int(cap.get(4))))
    total_frames = 0
    fake_frames = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        faces = detector.detect_faces(frame)
        for face in faces:
            x, y, w, h = face['box']
            face_img = frame[y:y+h, x:x+w]
            fake_prob = detect_fake(face_img)
            annotate_face(frame, face, fake_prob)
            if fake_prob > 0.5:
                fake_frames += 1
        out.write(frame)
        total_frames += 1

    cap.release()
    out.release()
    fake_ratio = round(fake_frames / total_frames, 2) if total_frames > 0 else 0
    return temp_output.name, total_frames, fake_frames, fake_ratio

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("🚀 Deepfake Detection App")

tab1, tab2, tab3 = st.tabs(["Webcam", "Image Upload", "Video Upload"])

# ----------------------------
# Webcam Tab
# ----------------------------
with tab1:
    st.header("Live Webcam Detection (10 seconds)")
    run_webcam = st.button("Start Webcam")

    if run_webcam:
        cap = cv2.VideoCapture(0)
        frame_placeholder = st.empty()
        results_placeholder = st.empty()
        start_time = time.time()
        results_list = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces = detector.detect_faces(frame)
            frame_results = []
            for face in faces:
                x, y, w, h = face['box']
                face_img = frame[y:y+h, x:x+w]
                fake_prob = detect_fake(face_img)
                result = annotate_face(frame, face, fake_prob)
                frame_results.append(result)
            results_list.extend(frame_results)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB")

            if time.time() - start_time > 10:  # auto close after 10 sec
                break

        cap.release()
        results_placeholder.write({
            "faces_detected": len(results_list),
            "results": results_list
        })

# ----------------------------
# Image Upload Tab
# ----------------------------
with tab2:
    st.header("Image Upload Detection")
    uploaded_image = st.file_uploader("Choose an image", type=["jpg","jpeg","png"])
    if uploaded_image:
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(uploaded_image.read())
        temp_file.close()

        image_rgb, results = process_image(temp_file.name)
        st.image(image_rgb, channels="RGB")
        st.json({
            "faces_detected": len(results),
            "results": results
        })

# ----------------------------
# Video Upload Tab
# ----------------------------
with tab3:
    st.header("Video Upload Detection")
    uploaded_video = st.file_uploader("Choose a video", type=["mp4","avi","mov"])
    if uploaded_video:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".avi")
        temp_file.write(uploaded_video.read())
        temp_file.close()

        video_path, total_frames, fake_frames, fake_ratio = process_video(temp_file.name)
        st.video(video_path)
        st.json({
            "total_frames": total_frames,
            "fake_frames": fake_frames,
            "fake_ratio": fake_ratio
        })
