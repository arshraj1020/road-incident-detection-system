# 🚦 AI-Powered Traffic Incident Analysis System

An intelligent traffic monitoring and incident analysis system that combines Deep Learning and Computer Vision techniques to detect, classify, and analyze road accidents from video streams.

The system integrates accident classification, object detection, multi-object tracking, and incident reporting to generate actionable traffic insights in real time.

---

## 📌 Features

### Accident Detection & Classification
- Detects traffic incidents from video footage.
- Classifies incidents into:
  - No Incident
  - Near Collision
  - Collision
- Provides confidence scores for predictions.

### Vehicle & Pedestrian Detection
- YOLOv8-based object detection.
- Detects:
  - Cars
  - Trucks
  - Buses
  - Motorcycles
  - Bicycles
  - Pedestrians
  - Animals

### Object Tracking
- Tracks moving objects across video frames.
- Determines movement direction.
- Generates traffic movement summaries.

### Traffic Analytics
- Vehicle counting.
- Pedestrian counting.
- Incident analysis.
- Scene understanding.

### Automated Reporting
- Generates structured incident reports.
- Produces CSV outputs for further analysis.
- Creates traffic narratives from detected events.

---

# 🏗️ Project Architecture

```text
traffic-analysis-system/
│
├── Accident_model_training.py
│   └── Accident Classification Training
│
├── Testing_of_Accident_pth.py
│   └── Model Evaluation & Testing
│
├── Yolo_model_Counter.py
│   └── Detection, Tracking & Counting
│
├── Both_mix_code_submission.py
│   └── Integrated Analysis Pipeline
│
└── accident_model.pth
    └── Trained Model Weights