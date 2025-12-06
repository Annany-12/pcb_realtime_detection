import cv2 as cv
import cvzone
from ultralytics import YOLO
import math
import numpy as np
from sort import Sort

# Load YOLO model
model = YOLO("best.pt")
classnames = model.names
print("Loaded classes:", classnames)

# Tracker
tracker = Sort(max_age=15, min_hits=2)

# Colors for each class
COLOR_MAP = {
    "Missing_hole": (0, 0, 255),
    "Mouse_bite": (255, 0, 0),
    "Open_circuit": (0, 255, 0),
    "Short": (0, 255, 255),
    "Spur": (255, 255, 0),
    "Spurious_copper": (255, 0, 255)
}

cap = cv.VideoCapture("pcb_conveyor_belt_1.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        print("🔁 Video ended. Restarting...")
        cap.set(cv.CAP_PROP_POS_FRAMES, 0)
        continue

    frame = cv.resize(frame, (int(frame.shape[1] * 0.9), int(frame.shape[0] * 0.9)))

    detections = []      # for SORT
    yolo_info = []       # store class+conf+box for later matching

    # Run YOLO inference
    results = model(frame, imgsz=640, conf=0.4)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = classnames[cls]

            detections.append([x1, y1, x2, y2, conf])     # for tracker
            yolo_info.append([x1, y1, x2, y2, class_name, conf])

    detections = np.array(detections)
    tracked_objects = tracker.update(detections)

    # ------------------------------
    # MATCH TRACKED BOX ↔ YOLO BOX
    # ------------------------------
    for obj in tracked_objects:
        x1, y1, x2, y2, track_id = obj.astype(int)

        # Find matching YOLO detection (IOU based)
        best_match = None
        best_iou = 0

        for det in yolo_info:
            dx1, dy1, dx2, dy2, cname, cconf = det
            
            # Compute IOU
            ix1 = max(x1, dx1)
            iy1 = max(y1, dy1)
            ix2 = min(x2, dx2)
            iy2 = min(y2, dy2)
            inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)

            box_area = (x2 - x1) * (y2 - y1)
            det_area = (dx2 - dx1) * (dy2 - dy1)
            union_area = box_area + det_area - inter_area

            iou = inter_area / union_area if union_area > 0 else 0

            if iou > best_iou:
                best_iou = iou
                best_match = det

        # If match found → use class + confidence
        if best_match is not None:
            _, _, _, _, class_name, confidence = best_match
            conf_text = f"{int(confidence * 100)}%"

            color = COLOR_MAP.get(class_name, (0, 255, 0))

            cv.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv.putText(frame, f"{class_name} {conf_text}",
                       (x1, y1 - 8),
                       cv.FONT_HERSHEY_SIMPLEX,
                       0.7, color, 2)
        else:
            # fallback: draw box only
            cv.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

    cv.imshow("PCB Defect Tracking", frame)
    
    if cv.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv.destroyAllWindows()
