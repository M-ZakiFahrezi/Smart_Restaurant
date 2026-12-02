
from ultralytics import YOLO
from pathlib import Path
import torch

# =====================================
# PERIKSA GPU
# =====================================

if not torch.cuda.is_available():
    raise RuntimeError(
        "GPU CUDA belum tersedia. Training dibatalkan."
    )

print("GPU:", torch.cuda.get_device_name(0))


# =====================================
# LOKASI CHECKPOINT
# =====================================

checkpoint = Path(
    "runs/detect/models/smart_restaurant_table/weights/last.pt"
)

if not checkpoint.exists():
    raise FileNotFoundError(
        f"Checkpoint tidak ditemukan: {checkpoint}"
    )

print("Checkpoint ditemukan:", checkpoint)


# =====================================
# LANJUTKAN TRAINING
# =====================================

model = YOLO(str(checkpoint))

print("\nMelanjutkan training menggunakan GPU...")

model.train(
    resume=True,
    device=0,
    workers=0
)

print("\nTraining selesai!")
