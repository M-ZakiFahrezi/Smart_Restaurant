
import cv2


def preprocess_image(frame):

    # 1. Resize Image
    resized = cv2.resize(frame, (640, 480))

    # 2. Grayscale Conversion
    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    # 3. Gaussian Blur
    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    return resized, gray, blurred

def detect_foreground(frame, background_subtractor):
    # Mengubah frame menjadi grayscale dan mengurangi noise
    _, _, blurred = preprocess_image(frame)

    # Memisahkan objek dari latar belakang
    foreground_mask = background_subtractor.apply(blurred)

    # Menghilangkan noise kecil
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    foreground_mask = cv2.morphologyEx(
        foreground_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    return foreground_mask