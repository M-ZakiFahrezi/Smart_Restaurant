
import cv2
from ultralytics import YOLO

# ==========================================
# 1. MEMUAT MODEL
# ==========================================

table_model = YOLO(
    "runs/detect/models/smart_restaurant_table/weights/best.pt"
)

person_model = YOLO("yolov8n.pt")

print("Model meja dan orang berhasil dimuat!")

# ==========================================
# 2. PENGATURAN
# ==========================================

camera_url = "http://192.168.18.76:8080/video"
cap = cv2.VideoCapture(camera_url)

if not cap.isOpened():
    print("Kamera tidak dapat diakses!")
    exit()

# Pengaturan stabilisasi
SMOOTHING = 0.35
TABLE_MISSING_TOLERANCE = 20

frame_count = 0

# Penyimpanan posisi objek
table_cache = {}
person_cache = {}

# ==========================================
# 3. FUNGSI STABILISASI POSISI
# ==========================================

def smooth_box(old_box, new_box):
    if old_box is None:
        return new_box

    return (
        SMOOTHING * new_box
        + (1 - SMOOTHING) * old_box
    )


def get_tracked_objects(results, cache, frame_number):
    objects = []

    boxes = results.boxes

    if boxes is None or boxes.id is None:
        return objects

    coordinates = boxes.xyxy.cpu().numpy()
    track_ids = boxes.id.int().cpu().tolist()

    for box, track_id in zip(coordinates, track_ids):

        if track_id in cache:
            old_box = cache[track_id]["box"]
            stable_box = smooth_box(old_box, box)
        else:
            stable_box = box

        cache[track_id] = {
            "box": stable_box,
            "last_seen": frame_number
        }

        objects.append((track_id, stable_box))

    return objects


# ==========================================
# 4. PROSES DETEKSI DAN TRACKING
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca kamera!")
        break

    frame_count += 1
    output = frame.copy()

    # --------------------------------------
    # Tracking meja menggunakan custom YOLO
    # --------------------------------------

    table_result = table_model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.25,
        imgsz=640,
        device=0,
        verbose=False
    )[0]

    # --------------------------------------
    # Tracking orang menggunakan YOLO
    # pretrained
    # --------------------------------------

    person_result = person_model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.35,
        imgsz=640,
        device=0,
        verbose=False
    )[0]

    # Ambil objek yang memiliki ID tracking
    tracked_tables = get_tracked_objects(
        table_result,
        table_cache,
        frame_count
    )

    tracked_people = get_tracked_objects(
        person_result,
        person_cache,
        frame_count
    )

    # ======================================
    # 5. GAMBAR MEJA
    # ======================================

    # Hapus cache meja yang terlalu lama hilang
    expired_tables = [
        track_id
        for track_id, data in table_cache.items()
        if frame_count - data["last_seen"] > TABLE_MISSING_TOLERANCE
    ]

    for track_id in expired_tables:
        del table_cache[track_id]

    # Gambar semua meja yang masih tersimpan
    for track_id, data in table_cache.items():

        x1, y1, x2, y2 = map(
            int, data["box"]
        )

        recently_detected = (
            frame_count - data["last_seen"] <= 2
        )

        color = (0, 255, 0) if recently_detected else (0, 200, 255)

        label = (
            f"Meja ID {track_id}"
            if recently_detected
            else f"Meja ID {track_id} - sementara"
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            output,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # ======================================
    # 6. GAMBAR ORANG
    # ======================================

    for track_id, box in tracked_people:

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (255, 100, 0),
            2
        )

        cv2.putText(
            output,
            f"Orang ID {track_id}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 100, 0),
            2
        )

    # ======================================
    # 7. INFORMASI DETEKSI
    # ======================================

    cv2.putText(
        output,
        f"Meja: {len(table_cache)} | Orang: {len(tracked_people)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Smart Restaurant - YOLO Tracking",
        output
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
