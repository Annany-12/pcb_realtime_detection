# import cv2 as cv
# import cvzone
# from ultralytics import YOLO
# import math
# import numpy as np

# # Load your trained model
# model = YOLO("best.pt")
# classnames = model.names

# # Custom colors per defect
# COLOR_MAP = {
#     "Missing_hole": (0, 0, 255),
#     "Mouse_bite": (255, 0, 0),
#     "Open_circuit": (0, 255, 0),
#     "Short": (0, 255, 255),
#     "Spur": (255, 255, 0),
#     "Spurious_copper": (255, 0, 255)
# }

# def detect_defects(image_path, output_path="pcb_output.jpg"):
#     img = cv.imread(image_path)
#     if img is None:
#         print("❌ Error: could not read image!")
#         return

#     # Optional resize
#     scale_percent = 40
#     width = int(img.shape[1] * scale_percent / 100)
#     height = int(img.shape[0] * scale_percent / 100)
#     img = cv.resize(img, (width, height))

#     # Inference
#     results = model(img, imgsz=640, conf=0.4)

#     for r in results:
#         for box in r.boxes:
#             x1, y1, x2, y2 = box.xyxy[0]
#             conf = float(box.conf[0])
#             cls = int(box.cls[0])
#             class_name = classnames[cls]

#             # Convert to ints
#             x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
#             conf_percent = math.ceil(conf * 100)

#             # Choose color
#             color = COLOR_MAP.get(class_name, (0, 255, 0))

#             # Draw clean thin rectangle
#             cv.rectangle(img, (x1, y1), (x2, y2), color, thickness=2)

#             # Label text
#             cvzone.putTextRect(
#                 img,
#                 f"{class_name} {conf_percent}%",
#                 [x1, max(20, y1 - 10)],
#                 scale=0.8,
#                 thickness=1,
#                 colorB=color,
#                 colorT=(255,255,255)
#             )

#     cv.imshow("PCB Defect Detection", img)
#     cv.waitKey(0)
#     cv.destroyAllWindows()

#     cv.imwrite(output_path, img)
#     print(f"✔ Output saved as {output_path}")


# # Run script
# image_path = input("Enter PCB Image Path: ")
# detect_defects(image_path)



















import cv2 as cv
import cvzone
from ultralytics import YOLO
import math
import numpy as np

# Load your trained model
model = YOLO("best.pt")
classnames = model.names

# Custom colors per defect
COLOR_MAP = {
    "Missing_hole": (0, 0, 255),
    "Mouse_bite": (255, 0, 0),
    "Open_circuit": (0, 255, 0),
    "Short": (0, 255, 255),
    "Spur": (255, 255, 0),
    "Spurious_copper": (255, 0, 255)
}

def resize_to_screen(img, max_width=1200, max_height=900):
    h, w = img.shape[:2]

    scale = min(max_width / w, max_height / h)

    if scale < 1:
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv.resize(img, (new_w, new_h))
    return img


def detect_defects(image_path, output_path="pcb_output.jpg"):
    img = cv.imread(image_path)
    if img is None:
        print("❌ Error: could not read image!")
        return

    original = img.copy()  # keep original for detection

    # Run inference on original size (better accuracy)
    results = model(original, imgsz=640, conf=0.4)

    # Resize AFTER detection (for display)
    img = resize_to_screen(original)

    # Ratio between original and resized
    rh = img.shape[0] / original.shape[0]
    rw = img.shape[1] / original.shape[1]

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = classnames[cls]

            # Convert to ints
            x1, y1, x2, y2 = map(int, [x1*rw, y1*rh, x2*rw, y2*rh])
            conf_percent = math.ceil(conf * 100)

            color = COLOR_MAP.get(class_name, (0, 255, 0))

            cv.rectangle(img, (x1, y1), (x2, y2), color, 2)

            cvzone.putTextRect(
                img,
                f"{class_name} {conf_percent}%",
                [x1, max(20, y1 - 10)],
                scale=0.8,
                thickness=1,
                colorB=color,
                colorT=(255, 255, 255)
            )

    cv.imshow("PCB Defect Detection", img)
    cv.waitKey(0)
    cv.destroyAllWindows()

    cv.imwrite(output_path, img)
    print(f"✔ Output saved as {output_path}")


# Run script
image_path = input("Enter PCB Image Path: ")
detect_defects(image_path)
