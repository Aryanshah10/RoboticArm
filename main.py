'''import os
import torch
from ultralytics import YOLO

if __name__ == "__main__":
    # Use NVIDIA GPU (CUDA device 0) if available, otherwise fall back to CPU
    device = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Training on Windows using device: {device} ({gpu_name})")

    model = YOLO("yolov8s-seg.pt")

    results = model.train(
        data="3D-Shape-1/data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,        # Safe for RTX 3050 (4GB/6GB VRAM); increase to 16 if you have 8GB+ VRAM
        workers=2,      # Safe inside __main__ on Windows (set to 0 if a paging file error occurs)
        device=device,
        patience=15
    )

    print("Training complete! Weights saved at: runs\\segment\\train\\weights\\best.pt")

from ultralytics import YOLO

model = YOLO("runs/segment/train/weights/best.pt")  # Update folder name if train2, train3, etc.
metrics = model.val(data="3D-Shape-1/data.yaml", workers=0)
print(f"Mask mAP50: {metrics.seg.map50:.3f} | Mask mAP50-95: {metrics.seg.map:.3f}")'''

import os
import glob
import cv2
import numpy as np
from ultralytics import YOLO

# ==========================================
# 1. Automatically Find Latest Trained Weights
# ==========================================
weight_files = "Robotics/runs/segment/train/weights/best.pt"

# Pick the most recently modified best.pt file
latest_weights =weight_files
print(f"Loading weights: {latest_weights}")

model = YOLO(latest_weights)
print(f"Loaded classes: {model.names}")

# ==========================================
# 2. Live Webcam Test (Masks + Centers)
# ==========================================
cap = cv2.VideoCapture(1)  # Change to 1 if using an external USB / Continuity camera

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera permissions or index.")

print("Press 'Q' in the video window to quit.")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    # Run segmentation inference (lower conf to 0.35 if testing tricky angles)
    results = model(frame, conf=0.45, verbose=False)
    result = results[0]

    # Draw segmentation masks and bounding boxes
    annotated_frame = result.plot()

    # Extract exact polygon border and geometric center (cx, cy) for each detected shape
    if result.masks is not None:
        for i, polygon in enumerate(result.masks.xy):
            if len(polygon) == 0:
                continue

            pts = np.int32([polygon])
            cls_id = int(result.boxes.cls[i])
            conf = float(result.boxes.conf[i])
            label = result.names[cls_id]

            # Calculate true center of mass from the mask polygon
            M = cv2.moments(pts)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

                cv2.circle(annotated_frame, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(
                    annotated_frame,
                    f"{label} {conf:.2f} ({cx},{cy})",
                    (cx + 8, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2,
                )

    cv2.imshow("YOLOv8-Seg Model Check", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)