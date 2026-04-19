# Multi-Modal Vehicle Intelligence Platform

- I built this  Multi-Modal Vehicle Intelligence Platform that pulls together vehicle data from different sources and spits out a clean service record. 
- It mixes computer vision for spotting vehicles and damage, an LLM to understand what the customer really wants, some data engineering to tie in metadata, and FastAPI to make it all run super fast in real-time.

Main idea- Take a vehicle image (like from CCTV), the customer's text request, and some vehicle metadata, then output  structured like below:

```json
{
   "vehicle_type": "SUV",
   "detected_damage": ["scratch","dent"],
   "customer_intent": "insurance claim",
   "service_priority": "high"
}
```

## System Architecture

**FastAPI (main.py, routes.py)** serves as the central hub connecting all components:

**Computer Vision Pipeline:**
- `models/vehicle_model.pth` (PyTorch ResNet18 for classification) 
- `detect_damage.py` (Kaggle damage detection)
- `models/vehicle_model.py` (vehicle type detection)

**LLM Pipeline:**
- `models/service_model.py` (Groq API for customer intent)

**Data Processing:**
- `data/metadata.py` (Pandas + Kaggle CarDekho data)
- `fusion_service.py` (multi-modal logic + priority scoring)

**API Endpoint:** `POST /analyze_vehicle`

## Data Pipeline

1. **Image Input** → vehicle_model.py + detect_damage.py → vehicle_type + damage list
2. **Text Input** → service_model.py (Groq LLM) → customer_intent  
3. **Metadata** → data/metadata.py → enrichment
4. **Fusion** → fusion_service.py → final JSON output

## What It Does

### Vehicle Classification
I used ResNet18 with transfer learning, trained it on the [Kaggle Vehicle Classification dataset](https://www.kaggle.com/datasets/mohamedmaher5/vehicle-classification) (~5600 images), and tweaked the last layers for my custom classes.

### Damage Detection
Got a basic pipeline going with the [Kaggle Car Damage Detection dataset](https://www.kaggle.com/datasets/eashankaushik/car-damage-detectionstage1) (dents, scratches, shatters). It's set up to swap in something like YOLO later for full object detection.

### Customer Intent
This part runs on Groq's LLM API—it figures out if the customer's after insurance, repairs, or just general stuff.

### Multi-Modal Fusion
Pulls together the image analysis, text intent, and some business rules to make that JSON output.

### FastAPI Setup
Real-time endpoint at `POST /analyze_vehicle`.

## Datasets I Used
- **Vehicle Classification**: [Kaggle](https://www.kaggle.com/datasets/mohamedmaher5/vehicle-classification) - ~5600 images across types
- **Damage Detection**: [Kaggle Car Damage](https://www.kaggle.com/datasets/eashankaushik/car-damage-detectionstage1) - dent/scratch/shatter classes
- **Customer Intent**: Kaggle customer support data for the logic
- **Vehicle Metadata**: [Kaggle CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) - fuel type, year, ownership, price

## Tech Stack
- Python
- FastAPI
- PyTorch (for ResNet18)
- Groq LLM API
- Pandas for metadata

## How to Run It
1. Clone the repo: `git clone <repo_link> && cd <project_folder>`
2. `pip install -r requirements.txt`
3. `uvicorn main:app --reload`
4. Hit the Swagger UI at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Sample Workflow
Upload a vehicle pic, type in the customer request, and it processes: CV for type and damage, LLM for intent, then JSON back.

## Next Steps
- Upgrade to full YOLO damage detection
- Fine-tune models on bigger datasets
- Dockerize and deploy to the cloud
- Add a dashboard UI

## It nutshell includes:
- End-to-end pipeline
- Multi-modal smarts
- Real-time API
- Transfer learning to make it quick to build

**Made by:** Sukanya
