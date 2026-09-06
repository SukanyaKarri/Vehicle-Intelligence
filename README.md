# Vehicle Intelligence — Multi‑Modal Vehicle Damage Analysis

A production-oriented multi‑modal system that analyzes vehicle images + customer text + metadata to produce a structured service/report. It combines computer vision (vehicle type classification, damage detection, damage severity & depth analysis, Grad‑CAM explainability), an LLM for customer intent and explanations, and a FastAPI service that ties the pieces together for realtime inference.

Key goals:
- Detect and classify vehicle damage (type and severity).
- Estimate repair cost and parts impacted.
- Explain findings (visuals and textual rationale).
- Provide actionable service recommendations (repair vs monitor, insurance advice).

---

## Highlights / Features
- Vehicle type classification using a ResNet18 transfer-learning checkpoint (`vehicle_model.pth`).
- Damage localization using Ultralytics YOLO (`models/best.pt`) with a CNN fallback.
- Damage type classification and Guided Grad‑CAM explainability (`damage_type_model.pth`).
- Depth‑based severity signal (MiDaS small) fused with CNN severity (`models/depth_model.py`).
- Rule-based and learned fusion logic to derive overall severity and service priority.
- LLM-based customer intent extraction and natural-language explanation (Groq API).
- FastAPI endpoints for image + text ingestion and a lightweight chat endpoint for Q&A.
- Output artifacts (overlay, gradcam masks, detection images, JSON report) written under `outputs/`.

---

## Datasets (links & repo paths)
These are the datasets referenced in the code, external links when available, and local dataset directories included (or expected) in this repository.

External public datasets:

- Vehicle classification dataset (ResNet transfer-learning reference)
  - https://www.kaggle.com/datasets/mohamedmaher5/vehicle-classification

- Car damage detection dataset (damage localization / classification reference)
  - https://www.kaggle.com/datasets/eashankaushik/car-damage-detectionstage1

- Vehicle metadata (CarDekho) used by services/metadata.py:
  - https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

Local/raw datasets included under the repository (check `data/raw_datasets/`):

- data/raw_datasets/Annotating vipposhan robo
- data/raw_datasets/Car Damge Seveirty Detection carDDv1l
- data/raw_datasets/Car Defect v4.v1
- data/raw_datasets/car-damage.v1i.yolov8

These local dataset folders are referenced by project scripts and experiments. The repository contains references to a DATASETS list in code (example):

```
DATASETS = [
    "data/raw_datasets/Annotating vipposhan robo",
    "data/raw_datasets/Car Damge Seveirty Detection carDDv1l",
    "data/raw_datasets/Car Defect v4.v1",
    "data/raw_datasets/car-damage.v1i.yolov8"
]
```

Notes:
- The CarDekho CSV is expected at: `data/metadata/CAR DETAILS FROM CAR DEKHO.csv` (services/metadata.py).
- Ensure all dataset directories and model checkpoints are present before running the server; see Quick start below.

If any of these datasets are derived from third-party sources, ensure you comply with their licenses before distributing or publishing derivative artifacts.

---

## Project structure (top-level)
```
api/                        HTTP routes and small UI/chat integration
models/                     CV models & explainability utilities
services/                   Higher-level services (LLM explainer, report generator, metadata)
utils/                      Helpers (cost estimator, part mapper, insurance_advisor, severity_score)
data/                       Metadata and raw dataset folders (data/metadata, data/raw_datasets)
outputs/                    Generated artifacts (saved images, report.json) — created at runtime
temp_uploads/               Temporary upload storage (created at runtime)
main.py                     FastAPI application entrypoint
requirements.txt            Python dependencies
config.py                   Fusion thresholds & weights used at runtime
README.md                   This file
```

How it fits together:
- `main.py` mounts API routers and static outputs; `api/routes.py` implements the main `/analyze_vehicle` flow (image + text + optional user-supplied vehicle type).
- The request flow: binary damage detector + YOLO → per-detection CNN damage type + severity → depth analysis & Grad‑CAM → fusion → cost/insurance logic → report + explanation.

---

## Quick start — Local (detailed)
Follow these steps to run the app locally from a fresh clone.

1) Clone the repo
```bash
git clone https://github.com/SukanyaKarri/Vehicle-Intelligence.git
cd Vehicle-Intelligence
```

2) (Optional) Create virtual environment and install dependencies
```bash
python -m venv .venv
source .venv/bin/activate        # on Windows use: .venv\\Scripts\\activate
pip install -r requirements.txt
```

3) Prepare required model files and datasets
- Place the following model files in the repository root (or update the code paths):
  - vehicle_model.pth          # expected by models/vehicle_model.py
  - damage_type_model.pth     # expected by models/damage_model_type.py
  - severity_model.pth        # expected by models/severity_model.py
  - models/best.pt            # YOLO weights used by models/yolo_damage_model.py

- Ensure metadata CSV and local raw datasets are available:
  - data/metadata/CAR DETAILS FROM CAR DEKHO.csv
  - data/raw_datasets/Annotating vipposhan robo
  - data/raw_datasets/Car Damge Seveirty Detection carDDv1l
  - data/raw_datasets/Car Defect v4.v1
  - data/raw_datasets/car-damage.v1i.yolov8

If you do not have these model files or dataset folders, the API will raise errors when attempting inference. For local development you can stub model files or add early checks (see suggested preflight script in next steps).

4) Set environment variables
```bash
# Required for LLM-based explanation/chat
export API_KEY="your_groq_api_key"

# (Optional) Force CPU only
export CUDA_VISIBLE_DEVICES=""
```

5) Create runtime folders (the API will create these if missing, but you can create them ahead of time)
```bash
mkdir -p outputs/original outputs/yolo_detections outputs/overlay outputs/gradcam temp_uploads
```

6) Start the server
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

7) Test the API with cURL (example)
```bash
curl -X POST "http://127.0.0.1:8000/analyze_vehicle" \
  -F "text=I want to claim insurance for a dent on the rear door" \
  -F "image=@/path/to/car.jpg" \
  -F "vehicle_type=car"
```

8) Visit Swagger UI
- http://127.0.0.1:8000/docs

---

## Run with GPU (recommended for inference)
- Ensure a CUDA-enabled PyTorch is installed per your CUDA version. If GPU is available, models that call `torch.device("cuda")` will use it automatically.
- Install torch with CUDA support per instructions at https://pytorch.org.

---

## Docker (suggested minimal image)
Below is a minimal Dockerfile you can use as a starting point (not included here):

1) Build image
```bash
docker build -t vehicle-intel:latest .
```
2) Run container (bind host port and mount models/data)
```bash
docker run --gpus all -p 8000:8000 \
  -v /local/path/models:/app/models \
  -v /local/path/data:/app/data \
  -e API_KEY="$API_KEY" \
  vehicle-intel:latest \
  uvicorn main:app --host 0.0.0.0 --port 8000
```

Adjust mounting paths and GPU flags depending on environment.

---

## API reference (representative)
- POST /analyze_vehicle
  - Form fields:
    - text (string) : customer request / message
    - vehicle_type (string, optional): e.g., "SUV" (if provided, skips classification)
    - image (file) : image/jpeg or png
  - Returns: JSON with vehicle, damage (detections[]), intent, report, explanation, metadata, images

- POST /analyze_experiment
  - File upload only, returns internal yolo/cnn labels and severity for experimenting with new damage classes.

- POST /chat
  - JSON: { "message": "...", "context": { ... } }
  - Uses the Groq LLM to answer questions based on the analysis context.

---

## Outputs & artifacts
- `outputs/report.json` — structured report produced by `generate_damage_report`.
- Visuals: `outputs/original/`, `outputs/yolo_detections/`, `outputs/overlay/`, `outputs/gradcam/`.
- Temporary uploads: `temp_uploads/` (files removed after processing).

---

## Troubleshooting & common errors
- Model not found: ensure the expected checkpoint filenames exist in the project root (vehicle_model.pth, damage_type_model.pth, etc.).
- LLM/Chat errors: ensure API_KEY is set; network access to Groq endpoints is required.
- Permission errors saving outputs: ensure the process user can write to `outputs/` and `temp_uploads/`.
- Slow CPU inference: enable GPU or downscale images before sending.

---

## Suggested next steps
- Add a preflight script (small Python script) that checks for required model files, depth model availability, and the Cardekho CSV before starting the server.
- Add Dockerfile + docker-compose and a simple healthcheck endpoint.
- Add automated tests for fusion logic and model I/O stubs.

---

## Contact / Author
- Maintainer: Sukanya
- Repo: SukanyaKarri/Vehicle-Intelligence
