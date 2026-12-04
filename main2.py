
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("Robotics/runs/segment/train/weights/best.pt")

# ---------- Camera intrinsics (replace with your calibration results) ----------
FX, FY, CX0, CY0 = 900.0, 900.0, 320.0, 240.0
K = np.array([[FX, 0, CX0], [0, FY, CY0], [0, 0, 1]], dtype=np.float64)
DIST = np.zeros(5)  # replace with calibrated distortion coefficients

# ---------- 1. COLOUR ----------
COLOR_NAMES = ["black", "white", "gray", "red", "orange", "yellow",
               "green", "cyan", "blue", "purple", "pink"]

def classify_pixels(hsv):
    h, s, v = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    conds = [
        v < 50,                          # black
        (s < 40) & (v > 180),            # white
        s < 40,                          # gray
        (h < 8) | (h >= 170),            # red
        (h >= 8) & (h < 22),             # orange
        (h >= 22) & (h < 35),            # yellow
        (h >= 35) & (h < 85),            # green
        (h >= 85) & (h < 100),           # cyan
        (h >= 100) & (h < 130),          # blue
        (h >= 130) & (h < 150),          # purple
        (h >= 150) & (h < 170),          # pink
    ]
    return np.select(conds, np.arange(len(conds)), default=2)

def dominant_color(frame, polygon):
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(polygon)], 255)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=2)  # drop edge pixels
    pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[mask > 0]
    if len(pixels) == 0:
        return "unknown"
    counts = np.bincount(classify_pixels(pixels), minlength=len(COLOR_NAMES))
    return COLOR_NAMES[int(np.argmax(counts))]

# ---------- 2A. 3D from KNOWN SIZE ----------
REAL_SIZE_MM = {"cube": 50.0, "sphere": 50.0}  # edit: real size per class (mm)

def xyz_from_size(polygon, label, cx, cy):
    if label not in REAL_SIZE_MM:
        return None
    (_, _), (w, h), _ = cv2.minAreaRect(np.float32(polygon))
    px = max(w, h)
    if px < 1:
        return None
    Z = FX * REAL_SIZE_MM[label] / px
    return ((cx - CX0) * Z / FX, (cy - CY0) * Z / FY, Z)  # camera frame, mm

# ---------- 2B. 3D from TABLE PLANE ----------
# One-time setup: put a checkerboard/ArUco marker flat on the table and run
# cv2.solvePnP(object_points, image_points, K, DIST) to get rvec, tvec.
# Marker corner = world origin, table plane = Z_world = 0.
RVEC = np.zeros((3, 1))          # replace with solvePnP result
TVEC = np.array([[0], [0], [500.0]])  # replace with solvePnP result

def xyz_from_plane(cx, cy, center_height_mm=25.0):
    R, _ = cv2.Rodrigues(RVEC)
    cam_origin_w = -R.T @ TVEC                                   # camera position in world
    ray_cam = np.linalg.inv(K) @ np.array([cx, cy, 1.0])         # pixel -> camera ray
    ray_w = R.T @ ray_cam.reshape(3, 1)                          # ray in world frame
    s = (center_height_mm - cam_origin_w[2, 0]) / ray_w[2, 0]    # hit plane at centre height
    P_world = cam_origin_w + s * ray_w
    P_cam = R @ P_world + TVEC
    return P_world.ravel(), P_cam.ravel()   # (table coords, camera coords), mm

# ---------- Main loop ----------
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    result = model(frame, conf=0.45, verbose=False)[0]
    annotated = result.plot()

    if result.masks is not None:
        for i, polygon in enumerate(result.masks.xy):
            if len(polygon) == 0:
                continue
            pts = np.int32([polygon])
            label = result.names[int(result.boxes.cls[i])]
            M = cv2.moments(pts)
            if M["m00"] == 0:
                continue
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]

            color = dominant_color(frame, polygon)
            P_world, P_cam = xyz_from_plane(cx, cy)   # or xyz_from_size(...)

            cv2.circle(annotated, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            text = f"{color} {label} cam(mm)=({P_cam[0]:.0f},{P_cam[1]:.0f},{P_cam[2]:.0f})"
            cv2.putText(annotated, text, (int(cx) + 8, int(cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.imshow("YOLOv8-Seg + Color + 3D", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()