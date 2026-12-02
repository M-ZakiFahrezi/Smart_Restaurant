import cv2
import streamlit as st

from preprocessing import preprocess_image, detect_foreground
from table_detection import TABLE_ROIS, draw_roi
from occupancy import detect_table_occupancy


# Konfigurasi halaman
st.set_page_config(
    page_title="Smart Restaurant Monitoring",
    page_icon="🍽️",
    layout="wide"
)

st.title("🍽️ Smart Restaurant Monitoring")
st.caption("Sistem Monitoring Ketersediaan Meja Restoran Secara Real-Time")


# Inisialisasi session state
if "running" not in st.session_state:
    st.session_state.running = False

if "cap" not in st.session_state:
    st.session_state.cap = None

if "background_subtractor" not in st.session_state:
    st.session_state.background_subtractor = None


# Tombol kontrol kamera
col_start, col_stop = st.columns(2)

with col_start:
    if st.button("▶️ Mulai Kamera", use_container_width=True):
        if not st.session_state.running:
            cap = cv2.VideoCapture(0)

            if cap.isOpened():
                st.session_state.cap = cap
                st.session_state.background_subtractor = (
                    cv2.createBackgroundSubtractorMOG2(
                        history=500,
                        varThreshold=50,
                        detectShadows=False
                    )
                )
                st.session_state.running = True
            else:
                cap.release()
                st.error("Kamera tidak dapat dibuka!")

with col_stop:
    if st.button("⏹️ Hentikan Kamera", use_container_width=True):
        st.session_state.running = False

        if st.session_state.cap is not None:
            st.session_state.cap.release()
            st.session_state.cap = None

        st.session_state.background_subtractor = None


st.divider()


# Area tampilan dashboard
@st.fragment(run_every=0.2)
def camera_dashboard():

    if not st.session_state.running:
        st.info("Kamera belum aktif. Klik tombol Mulai Kamera.")
        return

    cap = st.session_state.cap
    background_subtractor = st.session_state.background_subtractor

    ret, frame = cap.read()

    if not ret:
        st.error("Gagal membaca gambar dari kamera.")
        return

    # 1. Preprocessing
    resized, gray, blurred = preprocess_image(frame)

    # 2. Background Subtraction
    foreground_mask = detect_foreground(
        frame,
        background_subtractor
    )

    # 3. Deteksi status meja
    table_status = detect_table_occupancy(
        foreground_mask
    )

    # 4. Menampilkan area ROI dan status
    output = draw_roi(resized)

    occupied = 0
    available = 0

    for table_name, data in table_status.items():

        status = data["status"]
        percentage = data["percentage"]

        if status == "TERISI":
            occupied += 1
            color = (0, 0, 255)
        else:
            available += 1
            color = (0, 255, 0)

        x, y = TABLE_ROIS[table_name][0]

        cv2.putText(
            output,
            f"{status} ({percentage:.1f}%)",
            (x, y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    total_tables = len(table_status)

    usage_percentage = (
        occupied / total_tables * 100
        if total_tables > 0 else 0
    )

    # 5. Informasi statistik
    st.subheader("Statistik Meja")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Meja", total_tables)
    col2.metric("Meja Terisi", occupied)
    col3.metric("Meja Tersedia", available)
    col4.metric("Penggunaan Meja", f"{usage_percentage:.1f}%")

    # 6. Tampilan kamera
    st.subheader("Pemantauan Kamera")

    output_rgb = cv2.cvtColor(
        output,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        output_rgb,
        caption="Deteksi Status Meja Secara Real-Time",
        use_container_width=True
    )

    # 7. Detail status setiap meja
    st.subheader("Detail Status Meja")

    columns = st.columns(max(1, total_tables))

    for i, (table_name, data) in enumerate(table_status.items()):

        with columns[i]:
            st.markdown(f"**{table_name}**")

            if data["status"] == "TERISI":
                st.error("TERISI")
            else:
                st.success("TERSEDIA")

            st.caption(
                f"Deteksi: {data['percentage']:.2f}%"
            )


# Menjalankan dashboard
camera_dashboard()