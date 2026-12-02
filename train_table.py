
from ultralytics import YOLO
from pathlib import Path

# =====================================
# KONFIGURASI DATASET
# =====================================

DATASET_YAML = (
    "dataset/Restaurant Tables.v2i.yolov8/data.yaml"
)

# Memastikan data.yaml tersedia
if not Path(DATASET_YAML).exists():
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATASET_YAML}"
    )


# =====================================
# MEMUAT MODEL PRETRAINED
# =====================================

model = YOLO("yolov8n.pt")


# =====================================
# PROSES TRAINING
# =====================================

results = model.train(
    data=DATASET_YAML,

    epochs=80,
    imgsz=640,
    batch=8,

    patience=20,
    workers=0,

    project="models",
    name="smart_restaurant_table",

    pretrained=True,
    plots=True,
    save=True
)


print("\nTraining selesai!")
print("Model tersimpan di:")
print("models/smart_restaurant_table/weights/best.pt")
