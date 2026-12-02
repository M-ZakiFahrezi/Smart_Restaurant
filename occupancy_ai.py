
import time
import math
from collections import deque


class TableOccupancyAnalyzer:

    def __init__(
        self,
        history_size=10,
        occupied_threshold=0.60,
        available_threshold=0.40,
        sample_interval=0.5,
        min_samples=6,
        table_memory_seconds=8.0,
        smoothing=0.35,
        status_confirm_samples=2
    ):

        self.history_size = history_size
        self.occupied_threshold = occupied_threshold
        self.available_threshold = available_threshold
        self.sample_interval = sample_interval
        self.min_samples = min_samples
        self.table_memory_seconds = table_memory_seconds
        self.smoothing = smoothing
        self.status_confirm_samples = status_confirm_samples

        self.table_cache = {}
        self.next_table_id = 1
        self.last_sample_time = 0

    # Menghaluskan perubahan posisi bounding box
    def smooth_box(self, old_box, new_box):

        if old_box is None:
            return tuple(new_box)

        return tuple(
            self.smoothing * new_box[i]
            + (1 - self.smoothing) * old_box[i]
            for i in range(4)
        )

    # Menghitung Intersection over Union
    def calculate_iou(self, box1, box2):

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
        area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

        union = area1 + area2 - intersection

        if union <= 0:
            return 0

        return intersection / union

    # Menghitung jarak pusat dua bounding box
    def calculate_distance(self, box1, box2):

        center1 = (
            (box1[0] + box1[2]) / 2,
            (box1[1] + box1[3]) / 2
        )

        center2 = (
            (box2[0] + box2[2]) / 2,
            (box2[1] + box2[3]) / 2
        )

        return math.dist(center1, center2)

    # Mencocokkan meja baru dengan identitas sebelumnya
    def match_table(self, bbox, used_ids, current_time):

        best_id = None
        best_score = -1

        for table_id, data in self.table_cache.items():

            if table_id in used_ids:
                continue

            if current_time - data["last_seen"] > self.table_memory_seconds:
                continue

            old_box = data["box"]

            iou = self.calculate_iou(bbox, old_box)
            distance = self.calculate_distance(bbox, old_box)

            width = old_box[2] - old_box[0]
            height = old_box[3] - old_box[1]
            diagonal = math.sqrt(width ** 2 + height ** 2)

            max_distance = max(40, diagonal * 0.30)

            if iou < 0.15 and distance > max_distance:
                continue

            distance_score = max(
                0,
                1 - distance / max_distance
            )

            score = (iou * 0.7) + (distance_score * 0.3)

            if score > best_score:
                best_score = score
                best_id = table_id

        if best_score < 0.20:
            return None

        return best_id

    # Memeriksa apakah seseorang berada di area meja
    def is_person_at_table(self, person_box, table_box):

        px1, py1, px2, py2 = person_box
        tx1, ty1, tx2, ty2 = table_box

        person_area = max(
            1,
            (px2 - px1) * (py2 - py1)
        )

        ix1 = max(px1, tx1)
        iy1 = max(py1, ty1)
        ix2 = min(px2, tx2)
        iy2 = min(py2, ty2)

        intersection = 0

        if ix2 > ix1 and iy2 > iy1:
            intersection = (ix2 - ix1) * (iy2 - iy1)

        overlap_ratio = intersection / person_area

        center_x = (px1 + px2) / 2
        center_y = (py1 + py2) / 2

        center_inside = (
            tx1 <= center_x <= tx2
            and ty1 <= center_y <= ty2
        )

        return center_inside or overlap_ratio >= 0.20

    # Memperbarui status meja berdasarkan hasil deteksi
    def update_table_status(self, data, occupied_now):

        data["votes"].append(1 if occupied_now else 0)

        votes = data["votes"]

        if len(votes) < self.min_samples:
            return

        occupancy_ratio = sum(votes) / len(votes)

        if occupancy_ratio >= self.occupied_threshold:
            new_status = "TERISI"

        elif occupancy_ratio <= self.available_threshold:
            new_status = "TERSEDIA"

        else:
            return

        if new_status == data["status"]:
            data["status_candidate"] = data["status"]
            data["candidate_count"] = 0
            return

        if new_status == data["status_candidate"]:
            data["candidate_count"] += 1

        else:
            data["status_candidate"] = new_status
            data["candidate_count"] = 1

        if data["candidate_count"] >= self.status_confirm_samples:
            data["status"] = new_status
            data["candidate_count"] = 0

    # Proses utama analisis meja
    def analyze(self, people, tables):

        current_time = time.time()
        used_ids = set()

        # Tandai meja yang belum terdeteksi
        for data in self.table_cache.values():
            data["detected"] = False

        # Mencocokkan hasil deteksi meja
        for table in tables:

            bbox = tuple(table["bbox"])
            track_id = table.get("track_id")

            table_id = self.match_table(
                bbox,
                used_ids,
                current_time
            )

            # Membuat identitas baru jika meja belum dikenal
            if table_id is None:

                table_id = self.next_table_id
                self.next_table_id += 1

                self.table_cache[table_id] = {
                    "box": bbox,
                    "last_seen": current_time,
                    "track_id": track_id,
                    "votes": deque(maxlen=self.history_size),
                    "status": "MENGAMATI",
                    "status_candidate": "MENGAMATI",
                    "candidate_count": 0,
                    "detected": True
                }

            else:

                data = self.table_cache[table_id]

                data["box"] = self.smooth_box(
                    data["box"],
                    bbox
                )

                data["last_seen"] = current_time
                data["track_id"] = track_id
                data["detected"] = True

            used_ids.add(table_id)

        # Mengambil posisi orang yang terdeteksi
        person_boxes = [
            person["bbox"]
            for person in people
        ]

        # Memperbarui status sesuai interval
        if current_time - self.last_sample_time >= self.sample_interval:

            self.last_sample_time = current_time

            for data in self.table_cache.values():

                if not data["detected"]:
                    continue

                table_box = data["box"]

                occupied_now = any(
                    self.is_person_at_table(
                        person_box,
                        table_box
                    )
                    for person_box in person_boxes
                )

                self.update_table_status(
                    data,
                    occupied_now
                )

        # Menghapus data meja yang terlalu lama hilang
        expired_tables = [
            table_id
            for table_id, data in self.table_cache.items()
            if current_time - data["last_seen"] > self.table_memory_seconds
        ]

        for table_id in expired_tables:
            del self.table_cache[table_id]

        # Menyiapkan hasil untuk dashboard
        results = []

        for table_id, data in self.table_cache.items():

            x1, y1, x2, y2 = map(int, data["box"])

            results.append({
                "id": f"Meja {table_id}",
                "track_id": data["track_id"],
                "bbox": (x1, y1, x2, y2),
                "status": data["status"]
            })

        return results

    # Mengatur ulang data analisis
    def reset(self):

        self.table_cache.clear()
        self.next_table_id = 1
        self.last_sample_time = 0
