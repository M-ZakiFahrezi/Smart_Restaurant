import cv2
import time

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from camera import Camera
from ai_worker import AIWorker


app = FastAPI(
    title="Smart Restaurant",
    description="Sistem Monitoring Meja Restoran Berbasis AI",
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)


# Konfigurasi kamera Android
CAMERA_URL = "http://192.168.18.76:8080/video"


# Inisialisasi kamera dan AI
camera = Camera(CAMERA_URL)
ai_worker = AIWorker(camera)


@app.on_event("startup")
def startup_event():
    print("Menghubungkan kamera...")
    camera.start()

    print("Menjalankan AI Worker...")
    ai_worker.start()

    print("Smart Restaurant berhasil dijalankan!")


@app.on_event("shutdown")
def shutdown_event():
    ai_worker.stop()
    camera.stop()


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "templates" / "index.html")


# Streaming video hasil deteksi AI
def generate_frames():
    while True:
        frame = ai_worker.get_frame()

        if frame is None:
            time.sleep(0.05)
            continue

        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if not success:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# API informasi status meja
@app.get("/api/status")
def get_status():
    tables = ai_worker.get_status()

    total_meja = len(tables)
    meja_terisi = sum(
        1 for table in tables
        if table["status"] == "TERISI"
    )
    meja_tersedia = sum(
        1 for table in tables
        if table["status"] == "TERSEDIA"
    )

    frame = ai_worker.get_frame()

    frame_width = frame.shape[1] if frame is not None else 0
    frame_height = frame.shape[0] if frame is not None else 0

    return {
        "camera": "connected",
        "total_meja": total_meja,
        "meja_terisi": meja_terisi,
        "meja_tersedia": meja_tersedia,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "tables": tables
    }