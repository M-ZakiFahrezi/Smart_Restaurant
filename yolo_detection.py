
from pathlib import Path

import cv2
from ultralytics import YOLO

# Lokasi model
BASE_DIR = Path(__file__).resolve().parent

TABLE_MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "models"
    / "smart_restaurant_table"
    / "weights"
    / "best.pt"
)

PERSON_MODEL_PATH = BASE_DIR / "yolov8n.pt"

# Memuat dua model satu kali saat aplikasi dijalankan
table_model = YOLO(str(TABLE_MODEL_PATH))
person_model = YOLO(str(PERSON_MODEL_PATH))

print("Model meja dan orang berhasil dimuat!")

CONF_TABLE = 0.15
CONF_PERSON = 0.35


def detect_objects(frame):

    # Deteksi dan tracking meja menggunakan model custom
    table_result = table_model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=CONF_TABLE,
        imgsz=960,
        device=0,
        verbose=False
    )[0]

    # Deteksi dan tracking orang menggunakan YOLOv8
    person_result = person_model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=CONF_PERSON,
        imgsz=512,
        device=0,
        verbose=False
    )[0]

    people = []
    tables = []

    # Mengambil hasil deteksi meja
    if table_result.boxes is not None:

        for box in table_result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].cpu().tolist()
            )

            confidence = float(box.conf[0])
            track_id = (
                int(box.id[0])
                if box.id is not None
                else None
            )

            tables.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": confidence,
                "track_id": track_id
            })

    # Mengambil hasil deteksi orang
    if person_result.boxes is not None:

        for box in person_result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].cpu().tolist()
            )

            confidence = float(box.conf[0])
            track_id = (
                int(box.id[0])
                if box.id is not None
                else None
            )

            people.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": confidence,
                "track_id": track_id
            })

    # Menggambar hasil deteksi pada frame
    annotated_frame = frame.copy()

    for table in tables:

        x1, y1, x2, y2 = table["bbox"]
        track_id = table["track_id"]

        label = (
            f"Meja {track_id}"
            if track_id is not None
            else "Meja"
        )

        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 200, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 0),
            2
        )

    for person in people:

        x1, y1, x2, y2 = person["bbox"]

        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (255, 150, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            "Orang",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 150, 0),
            2
        )

    return annotated_frame, people, tables
