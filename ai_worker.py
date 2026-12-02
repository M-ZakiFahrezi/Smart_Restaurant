import cv2
import threading
import time

from yolo_detection import detect_objects
from occupancy_ai import TableOccupancyAnalyzer


class AIWorker:
    def __init__(self, camera):
        self.camera = camera
        self.analyzer = TableOccupancyAnalyzer()

        self.running = False
        self.thread = None

        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_status = []

    def start(self):
        if self.running:
            return

        self.running = True

        self.thread = threading.Thread(
            target=self._process_loop,
            daemon=True
        )

        self.thread.start()

    def _process_loop(self):
        while self.running:
            frame = self.camera.get_frame()

            if frame is None:
                time.sleep(0.01)
                continue

            try:
                # Deteksi meja dan orang menggunakan YOLO
                annotated_frame, people, tables = detect_objects(frame)

                # Analisis status meja
                statuses = self.analyzer.analyze(people, tables)

                # Gambar status pada setiap meja
                for table in statuses:
                    x1, y1, x2, y2 = table["bbox"]
                    status = table["status"]
                    table_id = table["id"]

                    color = (
                        (0, 200, 0)
                        if status == "TERISI"
                        else (0, 165, 255)
                    )

                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    cv2.putText(
                        annotated_frame,
                        f"{table_id}: {status}",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                with self.lock:
                    self.latest_frame = annotated_frame
                    self.latest_status = statuses

            except Exception as error:
                print(f"AI Processing Error: {error}")
                time.sleep(0.1)

    def get_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None

            return self.latest_frame.copy()

    def get_status(self):
        with self.lock:
            return list(self.latest_status)

    def stop(self):
        self.running = False

        if self.thread:
            self.thread.join(timeout=3)