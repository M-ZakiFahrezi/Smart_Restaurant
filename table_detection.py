import cv2
import numpy as np


def detect_objects(foreground_mask, frame):
    # Mencari kontur pada foreground mask
    contours, _ = cv2.findContours(
        foreground_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Salinan frame untuk menggambar hasil deteksi
    output = frame.copy()

    detected_objects = []

    for contour in contours:
        # Menghitung luas kontur
        area = cv2.contourArea(contour)

        # Mengabaikan objek yang terlalu kecil
        if area < 1000:
            continue

        # Mengambil posisi dan ukuran objek
        x, y, w, h = cv2.boundingRect(contour)

        # Menggambar kotak pada objek
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Menampilkan luas objek
        cv2.putText(
            output,
            f"Area: {int(area)}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

        detected_objects.append({
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "area": area
        })

    return output, detected_objects

import numpy as np


# Koordinat area meja pada gambar 640 x 480
TABLE_ROIS = {
    "Meja 1": [(50, 100), (280, 100), (280, 400), (50, 400)],
    "Meja 2": [(350, 100), (590, 100), (590, 400), (350, 400)]
}


def create_roi_mask(frame):
    # Membuat mask hitam sesuai ukuran gambar
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    # Membuat area putih pada setiap ROI
    for points in TABLE_ROIS.values():
        polygon = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [polygon], 255)

    return mask


def draw_roi(frame):
    output = frame.copy()

    for name, points in TABLE_ROIS.items():
        polygon = np.array(points, dtype=np.int32)

        # Menggambar batas area ROI
        cv2.polylines(
            output,
            [polygon],
            True,
            (255, 0, 0),
            2
        )

        # Menampilkan nama area
        x, y = points[0]
        cv2.putText(
            output,
            name,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

    return output