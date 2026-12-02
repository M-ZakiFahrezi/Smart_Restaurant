
import cv2

from yolo_detection import detect_objects
from occupancy_ai import TableOccupancyAnalyzer


PHONE_CAMERA_URL = "http://192.168.18.76 :8080/video"

# Membuat objek analisis status meja
analyzer = TableOccupancyAnalyzer(
    history_size=10,
    occupied_threshold=6
)

# Menghubungkan kamera HP
cap = cv2.VideoCapture(PHONE_CAMERA_URL)

if not cap.isOpened():
    print("Kamera HP tidak dapat dihubungkan!")
    exit()

print("Smart Restaurant AI berjalan.")
print("Tekan Q untuk keluar.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Gagal menerima video.")
        break

    # Deteksi orang dan meja menggunakan YOLO
    output, people, tables = detect_objects(frame)

    # Analisis status meja
    table_status = analyzer.analyze(people, tables)

    # Menggambar status pada setiap meja
    for table in table_status:

        x1, y1, x2, y2 = table["bbox"]
        status = table["status"]
        table_id = table["id"]

        if status == "TERISI":
            color = (0, 0, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        cv2.putText(
            output,
            f"{table_id}: {status}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    # Informasi jumlah deteksi
    cv2.putText(
        output,
        f"Orang: {len(people)} | Meja: {len(tables)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.imshow("Smart Restaurant - Occupancy Detection", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
