# LabelMind – AI-Assisted General-Purpose Image Annotation Platform

**An intelligent image annotation platform combining manual annotation tools with zero-shot object detection and prompt-based segmentation.**

## Overview

LabelMind is a general-purpose image annotation platform designed to simplify the process of creating and managing annotated image datasets. It combines traditional manual annotation tools with locally executed pretrained AI models to assist users in identifying objects and generating annotations.

The platform allows users to create projects, define custom labels, upload images, generate AI-assisted annotations, manually review and edit predictions, and export datasets in standard annotation formats.

Unlike domain-specific annotation systems, LabelMind supports user-defined categories, making it adaptable to different image domains.

## Key Features

- **Project Management:** Create and manage independent annotation projects.
- **Custom Labels:** Define labels according to the requirements of each project.
- **Image Upload:** Upload and manage images for annotation.
- **Manual Annotation:** Draw and edit bounding boxes manually.
- **AI-Assisted Object Detection:** Generate object detection proposals using OWLv2.
- **Prompt-Based Segmentation:** Use SAM2 with user-provided points to generate segmentation masks.
- **Annotation Editing:** Review, correct, and manage AI-generated annotations.
- **Undo and Redo:** Revert or restore annotation actions.
- **Canvas Navigation:** Zoom and pan across images.
- **Annotation Tracking:** Record annotation time and compare manual and AI-assisted workflows.
- **Dataset Evaluation:** Evaluate object detection predictions using precision, recall, F1-score and IoU.
- **Dataset Export:** Export annotations in supported formats, including COCO, YOLO and Pascal VOC.

## AI Models

### 1. OWLv2 – Zero-Shot Object Detection

- Model: `google/owlv2-base-patch16-ensemble`
- Performs open-vocabulary object detection using text prompts.
- Accepts user-defined labels as detection queries.
- Generates bounding-box predictions with confidence scores.
- Runs locally using pretrained model weights.

### 2. SAM2 – Prompt-Based Segmentation

- Model: `facebook/sam2.1-hiera-tiny`
- Generates object segmentation masks using user-provided prompt points.
- Helps refine object boundaries.
- Runs locally using pretrained model weights.

**Note:** Both models use pretrained weights. No task-specific fine-tuning is performed in the current implementation, and no hosted AI APIs are used.

## System Architecture

LabelMind follows a frontend-backend architecture:

1. **Frontend:** React.js and React-Konva provide the user interface and interactive annotation canvas.
2. **Backend:** FastAPI handles project management, image processing, annotation operations and AI model requests.
3. **Database:** SQLite stores project information, labels, images and annotations.
4. **AI Integration:** OWLv2 performs zero-shot object detection, while SAM2 performs prompt-based segmentation.
5. **Export and Evaluation:** Annotation data can be exported into supported formats and evaluated against benchmark ground truth.

## Technologies Used

| Category | Technologies |
|---|---|
| Frontend | React.js, JavaScript, CSS |
| Annotation Canvas | Konva.js, React-Konva |
| Backend | Python, FastAPI |
| Database | SQLite |
| Deep Learning | PyTorch |
| AI Models | OWLv2, SAM2 |
| Model Library | Hugging Face Transformers |
| Image Processing | Pillow, NumPy |
| Development Tools | VS Code, Git, GitHub |

## Evaluation

The OWLv2 object detection model was evaluated using the PASCAL VOC 2012 validation dataset.

**Evaluation configuration:**
- Images evaluated: 5,823
- Object categories: 20
- Confidence threshold: 0.15
- IoU threshold: 0.50
- Evaluation type: Zero-shot object detection

### Evaluation Results

| Metric | Result |
|---|---:|
| Precision | 47.73% |
| Recall | 84.62% |
| F1-Score | 61.03% |
| Mean Matched IoU | 89.21% |
| Average Inference Time | 0.457 seconds/image |

The results demonstrate the model's ability to identify objects across multiple categories. AI-generated annotations still require manual verification and correction.

**Dataset note:** PASCAL VOC 2012 was used for evaluation, not for model training or fine-tuning.

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Node.js and npm
- Git
- Sufficient RAM and GPU memory for local AI inference

### 1. Clone the Repository

```bash
git clone https://github.com/sakshi17317/LabelMind.git
cd LabelMind
```

### 2. Set Up the Python Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```cmd
venv\Scripts\activate
```

Install the backend dependencies listed in the project's dependency file, if provided.

### 3. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### 4. Download Pretrained Models

Download the required pretrained model weights:

- [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble)
- [SAM2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny)

The application expects the model weights to be available locally.

### 5. Run LabelMind

From the project root on Windows:

```cmd
start.bat
```

The application frontend is available at:

`http://localhost:5173`

The backend API is available at:

`http://127.0.0.1:8001`

## Project Structure

```text
LabelMind/
│
├── backend/
│   └── app/
│       ├── services/
│       │   ├── ai_detector.py
│       │   └── sam2_segmenter.py
│       ├── database.py
│       └── main.py
│
├── frontend/
│   └── src/
│       ├── App.jsx
│       ├── App.css
│       └── index.css
│
├── data/
│   ├── datasets/
│   └── uploads/
│
├── evaluation/
│   └── results/
│
├── exports/
├── models/
├── scripts/
├── docs/
├── start.bat
└── README.md
```

## Limitations

- Detection accuracy depends on the pretrained model and the selected confidence threshold.
- AI-generated annotations may contain false positives and missed detections.
- Manual verification is required to maintain annotation quality.
- Local AI inference requires adequate hardware resources.
- SAM2 segmentation quality depends on the placement of prompt points.
- The current implementation does not perform task-specific model fine-tuning.

## Future Scope

- Batch image annotation.
- Improved object detection and segmentation models.
- Active learning for uncertain predictions.
- Collaborative annotation and project sharing.
- Video annotation and object tracking.
- Additional dataset export and evaluation capabilities.

## References

1. Minderer et al. (2023). *Scaling Open-Vocabulary Object Detection*. [Research Paper](https://arxiv.org/abs/2306.09683)
2. Ravi et al. (2024). *SAM 2: Segment Anything in Images and Videos*. [Research Paper](https://arxiv.org/abs/2408.00714)
3. Everingham et al. (2012). *The PASCAL Visual Object Classes Challenge 2012*. [Dataset Website](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/)
4. [OWLv2 Documentation](https://huggingface.co/docs/transformers/model_doc/owlv2)
5. [SAM2 Repository](https://github.com/facebookresearch/sam2)

## Author

**Sakshi Manjrekar**

GitHub: [@sakshi17317](https://github.com/sakshi17317)

---

*LabelMind – Making image annotation more flexible, accessible and AI-assisted.*
