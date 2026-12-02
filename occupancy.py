import cv2
import numpy as np

from table_detection import TABLE_ROIS


# Batas minimal persentase objek untuk status terisi
OCCUPANCY_THRESHOLD = 5.0


def detect_table_occupancy(foreground_mask):
    table_status = {}

    for table_name, points in TABLE_ROIS.items():

        # Membuat mask khusus untuk satu meja
        table_mask = np.zeros(
            foreground_mask.shape,
            dtype=np.uint8
        )

        polygon = np.array(points, dtype=np.int32)

        cv2.fillPoly(
            table_mask,
            [polygon],
            255
        )

        # Mengambil piksel foreground di area meja
        table_area = cv2.bitwise_and(
            foreground_mask,
            table_mask
        )

        # Menghitung jumlah piksel area meja
        total_pixels = cv2.countNonZero(table_mask)

        # Menghitung jumlah piksel objek
        object_pixels = cv2.countNonZero(table_area)

        # Menghitung persentase objek
        if total_pixels > 0:
            occupancy_percentage = (
                object_pixels / total_pixels
            ) * 100
        else:
            occupancy_percentage = 0

        # Menentukan status meja
        if occupancy_percentage >= OCCUPANCY_THRESHOLD:
            status = "TERISI"
        else:
            status = "TERSEDIA"

        table_status[table_name] = {
            "status": status,
            "percentage": occupancy_percentage
        }

    return table_status