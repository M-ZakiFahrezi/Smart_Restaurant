
import cv2
from ultralytics import YOLO

# Memuat model hasil training
model = YOLO(
    "runs/detect/models/smart_restaurant_table/weights/best.pt"
)

# Menghubungkan kamera HP Android
camera_url = "http://192.168.18.76:8080/video"
cap = cv2.VideoCapture(camera_url)

if not cap.isOpened():
    print("Kamera tidak dapat diakses!")
    exit()

print("Model berhasil dimuat.")
print("Tekan Q untuk menghentikan pengujian.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal membaca frame kamera.")
        break

    # Deteksi meja menggunakan model hasil training
    results = model.predict(
        frame,
        conf=0.25,
        imgsz=640,
        device=0,
        verbose=False
    )

    # Menggambar hasil deteksi
    annotated_frame = results[0].plot()

    cv2.imshow("Smart Restaurant - Table Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
