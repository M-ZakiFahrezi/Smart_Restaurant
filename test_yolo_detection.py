
import cv2
from yolo_detection import detect_objects

PHONE_CAMERA_URL = "http://192.168.18.76:8080/video"

cap = cv2.VideoCapture(PHONE_CAMERA_URL)

if not cap.isOpened():
    print("Kamera HP tidak dapat dihubungkan!")
    exit()

print("Pengujian deteksi AI dimulai.")
print("Tekan Q untuk keluar.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal menerima video.")
        break

    # Deteksi objek
    output, people, tables = detect_objects(frame)

    # Informasi jumlah deteksi
    cv2.putText(
        output,
        f"Orang: {len(people)} | Meja: {len(tables)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.imshow("Smart Restaurant - AI Detection", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
