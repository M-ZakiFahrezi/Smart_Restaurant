import cv2

# Ganti dengan alamat IP HP kamu
PHONE_CAMERA_URL = "http://192.168.18.76:8080/video"


def start_phone_camera():

    cap = cv2.VideoCapture(PHONE_CAMERA_URL)

    if not cap.isOpened():
        print("Kamera HP tidak dapat dihubungkan!")
        return

    print("Kamera HP berhasil dihubungkan.")
    print("Tekan Q untuk keluar.")

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Gagal menerima video dari HP.")
            break

        # Menyesuaikan ukuran gambar
        frame = cv2.resize(frame, (640, 480))

        cv2.imshow("Smart Restaurant - Android Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_phone_camera()