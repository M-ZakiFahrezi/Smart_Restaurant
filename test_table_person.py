
import cv2
from ultralytics import YOLO

# =====================================
# 1. MEMUAT MODEL
# =====================================

# Model custom untuk mendeteksi meja
table_model = YOLO(
    "runs/detect/models/smart_restaurant_table/weights/best.pt"
)

# Model pretrained untuk mendeteksi orang
person_model = YOLO("yolov8n.pt")

print("Model meja dan orang berhasil dimuat!")

# =====================================
# 2. MENGHUBUNGKAN KAMERA HP
# =====================================

camera_url = "http://192.168.18.76:8080/video"
cap = cv2.VideoCapture(camera_url)

if not cap.isOpened():
    print("Kamera tidak dapat diakses!")
    exit()

# =====================================
# 3. PROSES DETEKSI REAL-TIME
# =====================================

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca frame kamera.")
        break

    # Deteksi meja
    table_results = table_model.predict(
        frame,
        conf=0.25,
        imgsz=640,
        device=0,
        verbose=False
    )

    # Deteksi orang (class 0 pada COCO)
    person_results = person_model.predict(
        frame,
        classes=[0],
        conf=0.35,
        imgsz=640,
        device=0,
        verbose=False
    )

    # Menggambar hasil deteksi meja
    output = table_results[0].plot(img=frame.copy())

    # Menggambar hasil deteksi orang
    output = person_results[0].plot(img=output)

    # Menampilkan jumlah deteksi
    jumlah_meja = len(table_results[0].boxes)
    jumlah_orang = len(person_results[0].boxes)

    cv2.putText(
        output,
        f"Meja: {jumlah_meja} | Orang: {jumlah_orang}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Smart Restaurant - Table & Person Detection", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =====================================
# 4. MENUTUP KAMERA
# =====================================

cap.release()
cv2.destroyAllWindows()
