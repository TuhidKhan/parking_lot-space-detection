# 🚗 Smart Parking Space Occupancy Detector

An end-to-end Computer Vision system that localizes parking bays and determines their real-time occupancy status (**Free**, **Occupied**, or **Partially Occupied**) using a fine-tuned **YOLOv8** model and an interactive **Streamlit** dashboard.

---

## 📌 Project Overview
Finding available parking spaces in congested commercial and residential areas is time-consuming and inefficient. This project automates parking lot monitoring using camera streams and deep learning object detection.

* **Input**: Static images or camera video feeds of parking lots.
* **Output**: Annotated detections with color-coded bounding boxes, occupancy counts, and vacancy percentages.
* **Architecture**: Transfer learning from `yolov8n.pt` fine-tuned on custom parking spot annotations.

---

## 🏗️ System Workflow & Architecture

```
[Raw CVAT XML Annotations + Images]
           │
           ▼
[utils/convert_to_yolo.py] ──> Calculates normalized (xc, yc, w, h) & splits into 80% Train / 20% Val
           │
           ▼
[train.py (YOLOv8 Nano)]   ──> Fine-tunes model on parking spots (30 epochs, CIoU Box Loss, BCE Class Loss)
           │
           ▼
[models/best.pt]           ──> High-accuracy custom detection weights
           │
           ▼
[app.py (Streamlit App)]   ──> Real-time web dashboard with OpenCV visualizer & KPI metrics
```

---

## 📂 Project Structure

```text
Parking_space_project_5/
│
├── dataset/                    # YOLO-formatted dataset
│   ├── images/
│   │   ├── train/              # 24 training images
│   │   └── val/                # 6 validation images
│   ├── labels/
│   │   ├── train/              # 24 YOLO label .txt files
│   │   └── val/                # 6 YOLO label .txt files
│   └── data.yaml               # YOLO dataset configuration
│
├── models/
│   └── best.pt                 # Trained weights file
│
├── utils/
│   ├── convert_to_yolo.py      # Polygon-to-YOLO bounding box converter & dataset splitter
│   └── detector.py             # Inference engine & OpenCV color-coding logic
│
├── app.py                      # Interactive Streamlit Web Application
├── train.py                    # YOLOv8 fine-tuning script
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 🎯 Classes & Color Palette
* 🟢 **Free Parking Space (Class 0)**: Open slot ready for parking.
* 🔴 **Occupied Parking Space (Class 1)**: Vehicle is parked inside the bay.
* 🟡 **Partially Occupied Space (Class 2)**: Vehicle is partially straddling or maneuvering.

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Dataset Preprocessing (If starting from raw data)
```bash
python utils/convert_to_yolo.py
```

### 3. Model Training
```bash
python train.py
```

### 4. Launch the Streamlit Web Application
```bash
streamlit run app.py
```

---

## 📊 Key Evaluation Metrics & Interview Concepts
* **Transfer Learning**: Rather than training from scratch, we leverage weights pre-trained on Microsoft COCO (`yolov8n.pt`). Low-level visual features (edges, corners, metal textures) are reused, enabling fast convergence on modest datasets.
* **Normalized Coordinates**: YOLO requires bounding boxes in normalized $(0.0 \text{ to } 1.0)$ coordinates so resolution scaling does not alter spatial ground truth.
* **Intersection over Union (IoU)**: Evaluates bounding box overlap between predicted and human-labeled ground truth bays.
* **Class Imbalance**: In real-world datasets, free and occupied spots vastly outnumber partially occupied spots.

---

## 👨‍💻 Developer
* **Developed by**: **Tuhid Khan**
* **GitHub**: [https://github.com/TuhidKhan](https://github.com/TuhidKhan)
* **LinkedIn**: [https://www.linkedin.com/in/tuhid-khan/](https://www.linkedin.com/in/tuhid-khan/)


## Portfolio demo

Run `streamlit run studio.py` at the repository root with the included requirements. The demo loads the original weights and accepts an image or camera capture. Use non-sensitive images up to 8 MB. Review outputs manually. The original entry point remains available.
