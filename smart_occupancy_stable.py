
import cv2
import time
from collections import deque
from ultralytics import YOLO

# ==========================================
# 1. MEMUAT MODEL
# ==========================================

table_model = YOLO(
    "runs/detect/models/smart_restaurant_table/weights/best.pt"
)

person_model = YOLO("yolov8n.pt")

print("Model berhasil dimuat!")

# ==========================================
# 2. PENGATURAN KAMERA DAN SISTEM
# ==========================================

camera_url = "http://192.168.18.76:8080/video"
cap = cv2.VideoCapture(camera_url)

if not cap.isOpened():
    print("Kamera tidak dapat diakses!")
    exit()

# Pengaturan sistem
CONF_TABLE = 0.25
CONF_PERSON = 0.35

SAMPLE_INTERVAL = 0.5       # Analisis setiap 0,5 detik
WINDOW_SIZE = 10            # 10 sampel = sekitar 5 detik
MIN_SAMPLES = 6             # Minimal 6 sampel sebelum menetapkan status

OCCUPIED_THRESHOLD = 0.60
AVAILABLE_THRESHOLD = 0.40

TABLE_MEMORY_SECONDS = 3.0
SMOOTHING = 0.35

# Penyimpanan data meja
table_cache = {}

last_sample_time = 0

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


# ==========================================
# 4. FUNGSI HUBUNGAN ORANG DENGAN MEJA
# ==========================================

def is_person_at_table(person_box, table_box):

    px1, py1, px2, py2 = person_box
    tx1, ty1, tx2, ty2 = table_box

    # Menghitung luas orang
    person_area = max(1, (px2 - px1) * (py2 - py1))

    # Menghitung area perpotongan
    ix1 = max(px1, tx1)
    iy1 = max(py1, ty1)
    ix2 = min(px2, tx2)
    iy2 = min(py2, ty2)

    intersection = 0

    if ix2 > ix1 and iy2 > iy1:
        intersection = (ix2 - ix1) * (iy2 - iy1)

    overlap_ratio = intersection / person_area

    # Titik tengah orang
    center_x = (px1 + px2) / 2
    center_y = (py1 + py2) / 2

    center_inside = (
        tx1 <= center_x <= tx2
        and ty1 <= center_y <= ty2
    )

    return center_inside or overlap_ratio >= 0.20


# ==========================================
# 5. PROSES DETEKSI DAN TRACKING
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca kamera!")
        break

    current_time = time.time()
    output = frame.copy()

    # Deteksi dan tracking meja
    table_result = table_model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=CONF_TABLE,
        imgsz=640,
        device=0,
        verbose=False
    )[0]

    # Deteksi dan tracking orang
    person_result = person_model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=CONF_PERSON,
        imgsz=640,
        device=0,
        verbose=False
    )[0]

    # ======================================
    # 6. MEMPERBARUI DATA MEJA
    # ======================================

    if table_result.boxes is not None:

        boxes = table_result.boxes

        if boxes.id is not None:

            coordinates = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.int().cpu().tolist()

            for box, track_id in zip(coordinates, track_ids):

                if track_id not in table_cache:

                    table_cache[track_id] = {
                        "box": box,
                        "last_seen": current_time,
                        "votes": deque(maxlen=WINDOW_SIZE),
                        "status": "MENGAMATI"
                    }

                else:

                    old_box = table_cache[track_id]["box"]

                    table_cache[track_id]["box"] = smooth_box(
                        old_box,
                        box
                    )

                    table_cache[track_id]["last_seen"] = current_time

    # ======================================
    # 7. MENGAMBIL POSISI ORANG
    # ======================================

    person_boxes = []

    if person_result.boxes is not None:

        person_boxes = [
            box.xyxy[0].cpu().numpy()
            for box in person_result.boxes
        ]

    # ======================================
    # 8. ANALISIS STATUS BERDASARKAN WAKTU
    # ======================================

    if current_time - last_sample_time >= SAMPLE_INTERVAL:

        last_sample_time = current_time

        for track_id, data in table_cache.items():

            table_box = data["box"]

            ada_orang = False

            for person_box in person_boxes:

                if is_person_at_table(person_box, table_box):
                    ada_orang = True
                    break

            # Simpan hasil pengamatan
            data["votes"].append(1 if ada_orang else 0)

            votes = data["votes"]

            if len(votes) >= MIN_SAMPLES:

                occupancy_ratio = sum(votes) / len(votes)

                if occupancy_ratio >= OCCUPIED_THRESHOLD:

                    data["status"] = "TERISI"

                elif occupancy_ratio <= AVAILABLE_THRESHOLD:

                    data["status"] = "TERSEDIA"

                # Jika hasil berada di antara ambang,
                # pertahankan status sebelumnya.

    # ======================================
    # 9. MENGHAPUS MEJA YANG LAMA HILANG
    # ======================================

    expired_tables = [
        track_id
        for track_id, data in table_cache.items()
        if current_time - data["last_seen"] > TABLE_MEMORY_SECONDS
    ]

    for track_id in expired_tables:
        del table_cache[track_id]

    # ======================================
    # 10. MENAMPILKAN STATUS MEJA
    # ======================================

    jumlah_terisi = 0
    jumlah_tersedia = 0
    jumlah_mengamati = 0

    for track_id, data in table_cache.items():

        x1, y1, x2, y2 = map(int, data["box"])

        status = data["status"]

        if status == "TERISI":
            color = (0, 0, 255)
            jumlah_terisi += 1

        elif status == "TERSEDIA":
            color = (0, 255, 0)
            jumlah_tersedia += 1

        else:
            color = (0, 200, 255)
            jumlah_mengamati += 1

        # Gambar area meja
        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            output,
            f"Meja {track_id}: {status}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # ======================================
    # 11. INFORMASI JUMLAH DAN ORANG
    # ======================================

    cv2.putText(
        output,
        f"Meja: {len(table_cache)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Terisi: {jumlah_terisi} | Tersedia: {jumlah_tersedia}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        f"Mengamati: {jumlah_mengamati} | Orang: {len(person_boxes)}",
        (20, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Smart Restaurant - Stable Occupancy",
        output
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
