
import cv2
from ultralytics import YOLO

# Ganti dengan alamat stream kamera HP milikmu
PHONE_CAMERA_URL = "http://192.168.18.76:8080/video"

# Memuat model YOLO pretrained
print("Memuat model YOLO...")
model = YOLO("yolo26n.pt")

# Menghubungkan kamera HP
cap = cv2.VideoCapture(PHONE_CAMERA_URL)

if not cap.isOpened():
    print("Kamera HP tidak dapat dihubungkan!")
    exit()

print("YOLO berhasil dijalankan!")
print("Tekan Q untuk keluar.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal menerima video dari kamera.")
        break

    # Deteksi orang dan meja makan
    results = model.predict(
        source=frame,
        classes=[0, 60],
        conf=0.35,
        verbose=False
    )

    # Menggambar hasil deteksi
    output = results[0].plot()

    cv2.imshow("Smart Restaurant - YOLO Detection", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
