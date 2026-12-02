import cv2
import json
import os
import numpy as np

# Ganti dengan alamat stream kamera HP kamu
PHONE_CAMERA_URL = "http://192.168.18.76:8080/video"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

WINDOW_NAME = "Smart Restaurant - ROI Configuration"

# Menyimpan titik yang sedang dipilih
current_points = []

# Menyimpan seluruh area meja
table_rois = {}


def mouse_callback(event, x, y, flags, param):
    global current_points

    # Klik kiri untuk menambahkan titik
    if event == cv2.EVENT_LBUTTONDOWN:

        if len(current_points) < 4:
            current_points.append([x, y])


def draw_configuration(frame):
    output = frame.copy()

    # Menggambar polygon yang sudah disimpan
    for name, points in table_rois.items():

        polygon = np.array(points, dtype=np.int32)

        cv2.polylines(
            output,
            [polygon],
            True,
            (0, 255, 0),
            2
        )

        x, y = points[0]

        cv2.putText(
            output,
            name,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Menggambar titik yang sedang dipilih
    for point in current_points:

        cv2.circle(
            output,
            tuple(point),
            5,
            (0, 0, 255),
            -1
        )

    # Menghubungkan titik sementara
    if len(current_points) >= 2:

        for i in range(len(current_points) - 1):

            cv2.line(
                output,
                tuple(current_points[i]),
                tuple(current_points[i + 1]),
                (0, 0, 255),
                2
            )

    # Menampilkan petunjuk
    instructions = [
        "Klik 4 titik sudut meja",
        "ENTER: Simpan meja",
        "U: Hapus titik terakhir",
        "Q: Selesai dan simpan semua meja"
    ]

    for i, instruction in enumerate(instructions):

        cv2.putText(
            output,
            instruction,
            (10, 25 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1
        )

    return output


def start_roi_configuration():

    global current_points

    cap = cv2.VideoCapture(PHONE_CAMERA_URL)

    if not cap.isOpened():
        print("Kamera HP tidak dapat dibuka!")
        return

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    print("=== KONFIGURASI AREA MEJA ===")
    print("Klik empat titik sudut setiap meja.")
    print("Tekan ENTER untuk menyimpan meja.")
    print("Tekan U untuk membatalkan titik terakhir.")
    print("Tekan Q untuk selesai.")

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Gagal menerima video.")
            break

        # Menyamakan ukuran gambar
        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, FRAME_HEIGHT)
        )

        output = draw_configuration(frame)

        cv2.imshow(WINDOW_NAME, output)

        key = cv2.waitKey(1) & 0xFF

        # ENTER untuk menyimpan area meja
        if key in (10, 13):

            if len(current_points) == 4:

                table_name = f"Meja {len(table_rois) + 1}"

                table_rois[table_name] = current_points.copy()

                print(f"{table_name} berhasil disimpan.")

                current_points.clear()

            else:
                print("Pilih tepat 4 titik terlebih dahulu.")

        # U untuk menghapus titik terakhir
        elif key == ord('u'):

            if current_points:
                current_points.pop()

        # Q untuk menyelesaikan konfigurasi
        elif key == ord('q'):
            break

    # Menyimpan konfigurasi meja
    if table_rois:

        with open("rois.json", "w") as file:

            json.dump(
                table_rois,
                file,
                indent=4
            )

        print("\nKonfigurasi meja berhasil disimpan!")
        print(f"Jumlah meja: {len(table_rois)}")

    else:
        print("Belum ada area meja yang disimpan.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_roi_configuration()