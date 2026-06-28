# Interactive Computer Vision Application using YOLO & Streamlit

An interactive, user-facing web application that leverages a state-of-the-art YOLO (You Only Look Once) deep learning model to perform object detection, localization, and class-selective image filtering via an intuitive UI.

## Project Overview
This repository bridges the gap between deep learning model inference and accessible web tools. Instead of running scripts in a terminal, this system loads a convolutional neural network object detector, parses spatial bounding coordinates, and presents an interactive interface where users can filter shown classifications dynamically.

### Key Features Implemented:
* **Asynchronous Resource Caching:** Leverages Streamlit’s `@st.cache_resource` decorator to optimize infrastructure runtime by loading the heavy YOLO neural network into memory exactly once.
* **Dynamic Coordinate Matrix Extraction:** Parses prediction results arrays to isolate spatial pixel vectors (`xyxy`), object classification confidence indexes (`conf`), and class IDs (`cls`).
* **Interactive Class-Selective Filtering:** Programmatically extracts only the *unique* object categories identified within an uploaded image and passes them into a multi-select dashboard widget (`st.multiselect`), letting users filter visible detections live.
* **On-the-Fly Bounding Box Rendering:** Coordinates image matrix conversions between PIL objects and NumPy arrays, using OpenCV (`cv2.rectangle` and `cv2.putText`) to draw dynamic bounding vectors and accuracy scores over targets.

## Repository Structure
```text
├── YOLOApp.py             # Core Streamlit vision application source script
├── requirements.txt       # Environment package dependencies
└── README.md              # Project portfolio documentation (this file)