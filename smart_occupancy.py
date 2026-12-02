
import cv2
from ultralytics import YOLO

# =====================================
# 1. MEMUAT MODEL
# =====================================

table_model = YOLO(
    "runs/detect/models/smart_restaurant_table/weights/best.pt"
)

person_model = YOLO("yolov8n.pt")

# =====================================
# 2. KAMERA
# =====================================

camera_url = "http://192.168.18.76:8080/video"
cap = cv2.VideoCapture(camera_url)

if not cap.isOpened():
    print("Kamera tidak dapat diakses!")
    exit()

# =====================================
# 3. FUNGSI MENGHITUNG OVERLAP
# =====================================

def calculate_overlap(person_box, table_box):

    px1, py1, px2, py2 = person_box
    tx1, ty1, tx2, ty2 = table_box

    # Hitung area perpotongan
    x1 = max(px1, tx1)
    y1 = max(py1, ty1)
    x2 = min(px2, tx2)
    y2 = min(py2, ty2)

    if x2 <= x1 or y2 <= y1:
        return 0

    intersection = (x2 - x1) * (y2 - y1)
    person_area = (px2 - px1) * (py2 - py1)

    if person_area <= 0:
        return 0

    return intersection / person_area


# =====================================
# 4. PROSES DETEKSI
# =====================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca frame!")
        break

    # Deteksi meja
    table_results = table_model.predict(
        frame,
        conf=0.25,
        imgsz=640,
        device=0,
        verbose=False
    )

    # Deteksi orang
    person_results = person_model.predict(
        frame,
        classes=[0],
        conf=0.35,
        imgsz=640,
        device=0,
        verbose=False
    )

    output = frame.copy()

    tables = table_results[0].boxes
    people = person_results[0].boxes

    jumlah_terisi = 0
    jumlah_tersedia = 0

    person_boxes = [
        box.xyxy[0].cpu().numpy()
        for box in people
    ]

    # =================================
    # 5. ANALISIS STATUS MEJA
    # =================================

    for index, table in enumerate(tables):

        table_box = table.xyxy[0].cpu().numpy()

        status_terisi = False
        overlap_terbesar = 0

        for person_box in person_boxes:

            overlap = calculate_overlap(
                person_box,
                table_box
            )

            overlap_terbesar = max(
                overlap_terbesar,
                overlap
            )

            # Ambang batas overlap
            if overlap >= 0.15:
                status_terisi = True

        x1, y1, x2, y2 = map(int, table_box)

        if status_terisi:
            status = "TERISI"
            color = (0, 0, 255)
            jumlah_terisi += 1
        else:
            status = "TERSEDIA"
            color = (0, 255, 0)
            jumlah_tersedia += 1

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            output,
            f"Meja {index + 1}: {status}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # =================================
    # 6. INFORMASI JUMLAH MEJA
    # =================================

    cv2.putText(
        output,
        f"Terisi: {jumlah_terisi} | Tersedia: {jumlah_tersedia}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Smart Restaurant - Occupancy Detection",
        output
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
