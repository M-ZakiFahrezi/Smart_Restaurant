import cv2
import threading
import time


class Camera:
    def __init__(self, camera_url):
        self.camera_url = camera_url
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        if self.running:
            return

        self.cap = cv2.VideoCapture(self.camera_url)

        if not self.cap.isOpened():
            raise RuntimeError("Kamera Android gagal dihubungkan")

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.running = True
        self.thread = threading.Thread(
            target=self._capture_loop,
            daemon=True
        )
        self.thread.start()

    def _capture_loop(self):
        while self.running:
            success, frame = self.cap.read()

            if success:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            if self.frame is None:
                return None

            return self.frame.copy()

    def stop(self):
        self.running = False

        if self.thread:
            self.thread.join(timeout=2)

        if self.cap:
            self.cap.release()
            self.cap = None