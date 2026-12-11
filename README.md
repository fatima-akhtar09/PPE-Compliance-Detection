# PPE Compliance Detection System

An AI-based Personal Protective Equipment (PPE) Compliance Detection System using computer vision and deep learning.

## Overview

This project detects Personal Protective Equipment (PPE) in images and videos to help identify whether safety equipment is being worn correctly.

The application provides three detection approaches:

- **YOLO:** A trained object detection model.
- **OWLv2:** An open-vocabulary object detection model.
- **Grounding DINO:** A text-guided object detection model.

The project includes a Streamlit web interface for running detections and comparing model inference times.

## Features

- Image-based PPE detection.
- Individual detection using YOLO, OWLv2 and Grounding DINO.
- Comparison of all three models on the same uploaded image.
- Inference-time comparison table.
- YOLO-based video detection.
- Dark Mode and Light Mode interface.
- Annotated detection outputs.

## Model Comparison

The following results were obtained from one image comparison run:

| Model | Inference Time |
|---|---:|
| YOLO | 0.44 seconds |
| OWLv2 | 159.33 seconds |
| Grounding DINO | 36.07 seconds |

*Note: Inference times depend on hardware, image size and execution conditions. These results represent a particular test run and are not accuracy measurements.*

## Technologies Used

- Python
- Streamlit
- PyTorch
- Ultralytics YOLO
- OWLv2
- Grounding DINO
- Computer Vision
- Hugging Face Transformers

## Project Structure

```text
PPE-Compliance-Detection/
│
├── app.py
├── video_detection.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── yolo_model.py
│   ├── owl_model.py
│   ├── grounding_dino_model.py
│   └── __init__.py
│
├── weight/
│   ├── best (1).pt
│   └── best (2).pt
│
└── .streamlit/
    └── config.toml
```

## Running the Application Locally

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate into the project directory:

```bash
cd PPE-Compliance-Detection
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

5. Open the local URL provided by Streamlit in your browser.

## Application Workflow

1. Select a detection model.
2. Choose image or video input.
3. Upload the input file.
4. Run individual detection or compare all three models.
5. View annotated outputs and inference-time results.

## Project Goal

The goal is to explore and compare different AI-based object detection approaches for PPE compliance monitoring, considering their detection capabilities and computational performance.

---

**Project:** PPE Compliance Detection System  
**Interface:** Streamlit  
**Models:** YOLO, OWLv2 and Grounding DINO
