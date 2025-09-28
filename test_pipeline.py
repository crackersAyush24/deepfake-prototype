import cv2
import os
import numpy as np
from mtcnn import MTCNN
import time

# ---- Fake Detection Dummy Function (replace with your trained model) ----
def detect_fake(frame):
    # Replace with your trained ML/DL model
    prob_fake = np.random.rand()
    return prob_fake

# ---- Process a single image ----
def process_image(image_path, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return
    
    detector = MTCNN()
    faces = detector.detect_faces(frame)
    
    if not faces:
        print("❌ No face detected in image.")
        return
    
    results = []
    for i, face in enumerate(faces):
        prob_fake = detect_fake(frame)
        results.append(prob_fake)
        label = f"Fake probability: {prob_fake:.2f}"
        
        x, y, w, h = face['box']
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, (0, 255, 0), 2)
        
        print(f"[IMAGE] Face {i+1}: {label}")
    
    out_path = os.path.join(output_dir, "result_image.jpg")
    cv2.imwrite(out_path, frame)
    print(f"[SAVED] Output saved to {out_path}")

    # Final Verdict
    avg_prob = np.mean(results)
    if avg_prob >= 0.5:
        print(f"\nFinal Verdict: ❌ Deepfake Detected (Confidence: {avg_prob:.2f})")
    else:
        print(f"\nFinal Verdict: ✅ Real Image (Confidence: {1 - avg_prob:.2f})")

# ---- Process a video ----
def process_video(video_path, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    detector = MTCNN()
    results = []
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        
        faces = detector.detect_faces(frame)
        for i, face in enumerate(faces):
            prob_fake = detect_fake(frame)
            results.append(prob_fake)
            label = f"Fake probability: {prob_fake:.2f}"
            
            x, y, w, h = face['box']
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.6, (0, 255, 0), 2)
            
            print(f"[VIDEO Frame {frame_count}] Face {i+1}: {label}")
        
        out_path = os.path.join(frames_dir, f"frame_{frame_count:03d}.jpg")
        cv2.imwrite(out_path, frame)
    
    cap.release()
    
    # Final Verdict
    if results:
        avg_prob = np.mean(results)
        if avg_prob >= 0.5:
            print(f"\nFinal Verdict: ❌ Deepfake Detected (Confidence: {avg_prob:.2f})")
        else:
            print(f"\nFinal Verdict: ✅ Real Video (Confidence: {1 - avg_prob:.2f})")
    else:
        print("\nNo faces detected. Could not classify video.")
    
    print(f"[DONE] Video processed. Frames saved in {frames_dir}")

# ---- Webcam Real-time Detection (Auto close 5 seconds) ----
def process_webcam(output_dir="output", duration=10):
    os.makedirs(output_dir, exist_ok=True)
    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(0)
    detector = MTCNN()
    results = []
    frame_count = 0
    
    print(f"Webcam detection started. Auto-closing after {duration} seconds...")
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        
        faces = detector.detect_faces(frame)
        frame_results = []
        
        for i, face in enumerate(faces):
            prob_fake = detect_fake(frame)
            results.append(prob_fake)
            frame_results.append(prob_fake)
            
            label_face = "Fake" if prob_fake >= 0.5 else "Real"
            label_text = f"{label_face}: {prob_fake:.2f}"
            
            x, y, w, h = face['box']
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        
        # Show verdict at top of screen
        if frame_results:
            avg_frame_prob = np.mean(frame_results)
            verdict_text = "❌ FAKE" if avg_frame_prob >= 0.5 else "✅ REAL"
            color = (0,0,255) if avg_frame_prob >= 0.5 else (0,255,0)
        else:
            verdict_text = "No face detected"
            color = (0,255,255)
        cv2.putText(frame, verdict_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        cv2.imshow("Deepfake Webcam Detection", frame)
        
        # Save every 10th frame to reduce lag
        if frame_count % 10 == 0:
            out_path = os.path.join(frames_dir, f"frame_{frame_count:03d}.jpg")
            cv2.imwrite(out_path, frame)
        
        # Auto-close after duration
        if time.time() - start_time > duration:
            break
        
        # Allow manual quit with 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"[DONE] Webcam frames saved in {frames_dir}")

# ---- MAIN ENTRY ----
if __name__ == "__main__":
    import sys
    input_path = sys.argv[1] if len(sys.argv) > 1 else None
    
    if input_path is None:
        print("⚠️ No file provided. Starting webcam detection...")
        process_webcam()
    elif input_path.lower().endswith((".jpg", ".png", ".jpeg")):
        process_image(input_path)
    elif input_path.lower().endswith(".mp4"):
        process_video(input_path)
    else:
        print("❌ Unsupported file type. Use .jpg/.png/.jpeg or .mp4")
