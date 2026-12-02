
import cv2
import time
import threading
import streamlit as st
import pandas as pd

from yolo_detection import detect_objects
from occupancy_ai import TableOccupancyAnalyzer


# ==========================================
# 1. KONFIGURASI
# ==========================================

PHONE_CAMERA_URL = "http://192.168.18.76 :8080/video"

PROCESS_WIDTH = 960
DASHBOARD_REFRESH = 0.2


st.set_page_config(
    page_title="Smart Restaurant AI",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. DESAIN DASHBOARD
# ==========================================

st.markdown("""
<style>
    .stApp {
        background: #0b1120;
        color: #f1f5f9;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(120deg, #172554, #102a43);
        border: 1px solid #263c5a;
        border-radius: 18px;
        padding: 25px 28px;
        margin-bottom: 22px;
    }

    .hero-title {
        font-size: 30px;
        font-weight: 750;
        color: #ffffff;
    }

    .hero-subtitle {
        font-size: 13px;
        color: #a9bdd4;
        margin-top: 5px;
    }

    .section-title {
        color: #e2e8f0;
        font-size: 19px;
        font-weight: 700;
        margin-bottom: 12px;
    }

    .status-label {
        color: #94a3b8;
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
    }

    [data-testid="stMetric"] {
        background: #151f31;
        border: 1px solid #26364c;
        border-radius: 14px;
        padding: 17px;
    }

    [data-testid="stMetricLabel"] {
        color: #a8b5c7;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc;
        font-weight: 750;
    }

    [data-testid="stImage"] {
        border-radius: 14px;
        overflow: hidden;
    }

    div.stButton > button {
        border-radius: 10px;
        min-height: 43px;
        font-weight: 650;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #26364c;
        border-radius: 12px;
        overflow: hidden;
    }

    hr {
        border-color: #26364c;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. ANALYZER
# ==========================================

def create_analyzer():

    return TableOccupancyAnalyzer(
        history_size=10,
        occupied_threshold=0.60,
        available_threshold=0.40,
        sample_interval=0.5,
        min_samples=6,
        table_memory_seconds=3.0,
        smoothing=0.35
    )


# ==========================================
# 4. SISTEM KAMERA DAN AI BACKGROUND
# ==========================================

class CameraWorker:

    def __init__(self, camera_url):

        self.cap = cv2.VideoCapture(camera_url)

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                "Kamera HP tidak dapat dihubungkan."
            )

        self.running = threading.Event()
        self.running.set()

        self.lock = threading.Lock()
        self.analyzer_lock = threading.Lock()

        self.analyzer = create_analyzer()

        self.latest_frame = None
        self.latest_processed = None

        self.frame_sequence = 0
        self.processed_sequence = 0

        self.latest_data = []
        self.people_count = 0
        self.detected_table_count = 0

        self.last_error = None

        # Thread pengambilan gambar
        self.capture_thread = threading.Thread(
            target=self.capture_loop,
            daemon=True
        )

        # Thread pemrosesan AI
        self.ai_thread = threading.Thread(
            target=self.ai_loop,
            daemon=True
        )

        self.capture_thread.start()
        self.ai_thread.start()

    # --------------------------------------
    # Mengambil frame kamera terus-menerus
    # --------------------------------------

    def capture_loop(self):

        while self.running.is_set():

            ret, frame = self.cap.read()

            if not ret:
                self.last_error = "Gagal membaca kamera."
                time.sleep(0.03)
                continue

            with self.lock:

                self.latest_frame = frame
                self.frame_sequence += 1
                self.last_error = None

    # --------------------------------------
    # Memproses frame menggunakan YOLO
    # --------------------------------------

    def ai_loop(self):

        last_sequence = -1

        while self.running.is_set():

            with self.lock:

                if self.latest_frame is None:
                    frame = None
                    sequence = -1

                else:
                    frame = self.latest_frame.copy()
                    sequence = self.frame_sequence

            if frame is None or sequence == last_sequence:
                time.sleep(0.005)
                continue

            last_sequence = sequence

            try:

                # Mengurangi ukuran frame untuk pemrosesan
                height, width = frame.shape[:2]

                if width > PROCESS_WIDTH:

                    new_height = int(
                        height * PROCESS_WIDTH / width
                    )

                    frame = cv2.resize(
                        frame,
                        (PROCESS_WIDTH, new_height),
                        interpolation=cv2.INTER_AREA
                    )

                # Deteksi dua model YOLO
                output, people, tables = detect_objects(frame)

                # Analisis status meja
                with self.analyzer_lock:

                    table_status = self.analyzer.analyze(
                        people,
                        tables
                    )

                # Menggambar status meja
                for table in table_status:

                    x1, y1, x2, y2 = table["bbox"]

                    status = table["status"]

                    if status == "TERISI":
                        color = (60, 75, 245)

                    elif status == "TERSEDIA":
                        color = (60, 200, 110)

                    else:
                        color = (0, 200, 255)

                    cv2.rectangle(
                        output,
                        (x1, y1),
                        (x2, y2),
                        color,
                        3
                    )

                    cv2.putText(
                        output,
                        f'{table["id"]}: {status}',
                        (x1, max(y1 - 12, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                # Menyimpan hasil terbaru
                with self.lock:

                    self.latest_processed = cv2.cvtColor(
                        output,
                        cv2.COLOR_BGR2RGB
                    )

                    self.latest_data = table_status.copy()
                    self.people_count = len(people)
                    self.detected_table_count = len(tables)

                    self.processed_sequence = sequence
                    self.last_error = None

            except Exception as error:

                self.last_error = str(error)
                time.sleep(0.05)

    # --------------------------------------
    # Mengambil hasil untuk dashboard
    # --------------------------------------

    def get_snapshot(self):

        with self.lock:

            frame = (
                self.latest_processed.copy()
                if self.latest_processed is not None
                else None
            )

            data = self.latest_data.copy()

            people = self.people_count
            detected_tables = self.detected_table_count

            error = self.last_error

        return frame, data, people, detected_tables, error

    # --------------------------------------
    # Reset analisis tanpa mematikan kamera
    # --------------------------------------

    def reset_analysis(self):

        with self.analyzer_lock:
            self.analyzer.reset()

        with self.lock:
            self.latest_data = []

    # --------------------------------------
    # Menghentikan kamera dan thread
    # --------------------------------------

    def stop(self):

        self.running.clear()

        self.cap.release()

        self.capture_thread.join(timeout=1)
        self.ai_thread.join(timeout=2)


# ==========================================
# 5. SESSION STATE
# ==========================================

if "worker" not in st.session_state:
    st.session_state.worker = None


# ==========================================
# 6. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-title">🍽️ Smart Restaurant</div>
    <div class="hero-subtitle">
        Intelligent Table Occupancy Monitoring System
        <br>
        Computer Vision · YOLO · OpenCV
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 7. KONTROL MONITORING
# ==========================================

col_start, col_stop, col_reset = st.columns(3)

with col_start:

    if st.button(
        "▶ Mulai Monitoring",
        type="primary",
        use_container_width=True
    ):

        if st.session_state.worker is None:

            try:

                st.session_state.worker = CameraWorker(
                    PHONE_CAMERA_URL
                )

                st.success("Monitoring berhasil dimulai.")

            except Exception as error:

                st.error(str(error))


with col_stop:

    if st.button(
        "■ Hentikan Monitoring",
        use_container_width=True
    ):

        if st.session_state.worker is not None:

            st.session_state.worker.stop()
            st.session_state.worker = None

            st.success("Monitoring dihentikan.")


with col_reset:

    if st.button(
        "↻ Reset Analisis",
        use_container_width=True
    ):

        if st.session_state.worker is not None:

            st.session_state.worker.reset_analysis()

        st.success("Analisis berhasil direset.")


st.divider()


# ==========================================
# 8. DASHBOARD REAL-TIME
# ==========================================

@st.fragment(run_every=DASHBOARD_REFRESH)
def update_dashboard():

    worker = st.session_state.worker

    if worker is None:

        st.info(
            "Kamera belum aktif. Tekan Mulai Monitoring "
            "untuk memulai pemantauan."
        )

        return

    frame, table_status, people, detected_tables, error = (
        worker.get_snapshot()
    )

    if error is not None and frame is None:

        st.warning(error)
        return

    if frame is None:

        st.info("Menunggu gambar dari kamera...")
        return

    # Menghitung ringkasan
    total = len(table_status)

    occupied = sum(
        table["status"] == "TERISI"
        for table in table_status
    )

    available = sum(
        table["status"] == "TERSEDIA"
        for table in table_status
    )

    observing = sum(
        table["status"] == "MENGAMATI"
        for table in table_status
    )

    usage = (
        occupied / total * 100
        if total > 0
        else 0
    )

    # --------------------------------------
    # METRICS
    # --------------------------------------

    st.markdown(
        '<div class="section-title">Ringkasan Monitoring</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Meja", total)
    c2.metric("Meja Terisi", occupied)
    c3.metric("Meja Tersedia", available)
    c4.metric("Penggunaan", f"{usage:.1f}%")

    st.markdown("---")

    # --------------------------------------
    # LIVE CAMERA
    # --------------------------------------

    video_col, info_col = st.columns(
        [1.8, 1],
        gap="large"
    )

    with video_col:

        st.markdown(
            '<div class="section-title">Live Camera Monitoring</div>',
            unsafe_allow_html=True
        )

        st.image(
            frame,
            use_container_width=True
        )

        st.caption(
            f"Camera Live · {people} orang terdeteksi "
            f"· {detected_tables} meja terdeteksi"
        )

    # --------------------------------------
    # STATUS SUMMARY
    # --------------------------------------

    with info_col:

        st.markdown(
            '<div class="section-title">Status Area</div>',
            unsafe_allow_html=True
        )

        st.metric("Sedang Mengamati", observing)

        st.metric("Jumlah Orang", people)

        st.metric("Meja Terdeteksi", detected_tables)

        if error is not None:
            st.warning(error)

    st.markdown("---")

    # --------------------------------------
    # TABLE STATUS
    # --------------------------------------

    st.markdown(
        '<div class="section-title">Status Setiap Meja</div>',
        unsafe_allow_html=True
    )

    if table_status:

        table_data = []

        for table in table_status:

            table_data.append({
                "Nomor Meja": table["id"],
                "Status": table["status"],
                "ID Tracking": table["track_id"]
            })

        df = pd.DataFrame(table_data)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("Belum ada meja yang berhasil dideteksi.")


update_dashboard()


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown("""
<div style="
    text-align:center;
    color:#64748b;
    font-size:12px;
    padding:25px 0 5px 0;
">
    SMART RESTAURANT · AI-BASED TABLE MONITORING
</div>
""", unsafe_allow_html=True)
