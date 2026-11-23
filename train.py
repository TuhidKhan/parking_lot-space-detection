import os
import shutil
from ultralytics import YOLO

def train_model(epochs=30, batch_size=8, imgsz=640):
    print("=" * 60)
    print("🚗 Starting YOLOv8 Fine-Tuning for Parking Space Detection")
    print(f"Hyperparameters: Epochs={epochs}, Batch Size={batch_size}, Image Size={imgsz}")
    print("=" * 60)

    # 1. Load pretrained YOLOv8 Nano model (COCO weights)
    model = YOLO("yolov8n.pt")

    # 2. Train on our dataset
    yaml_path = os.path.abspath("dataset/data.yaml")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        project="runs/train",
        name="parking_yolov8",
        exist_ok=True,
        save=True,
        device="cpu", # explicitly safe for laptop without requiring dedicated GPU
        verbose=True
    )

    # 3. Ensure models directory exists and copy the best weights
    os.makedirs("models", exist_ok=True)
    best_weights_src = os.path.join("runs", "train", "parking_yolov8", "weights", "best.pt")
    target_weights_dst = os.path.join("models", "best.pt")

    if os.path.exists(best_weights_src):
        shutil.copy2(best_weights_src, target_weights_dst)
        print("=" * 60)
        print(f"✅ Training Complete! Best model saved to: {target_weights_dst}")
        print("=" * 60)
    else:
        print("⚠️ Warning: best.pt was not found at expected path.")

if __name__ == "__main__":
    train_model(epochs=30, batch_size=8, imgsz=640)
