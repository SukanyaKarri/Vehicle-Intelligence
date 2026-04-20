from fastapi import APIRouter, UploadFile, File, Form
import os, uuid, shutil

from models.vehicle_model import detect_vehicle
from models.damage_model_type import detect_damage_type, analyze_damage_depth
from models.intent_model import detect_intent
from services.fusion_service import create_service_request
from models.binary_model import detect_clean_or_damage
from models.yolo_damage_model import detect_damage_yolo




router = APIRouter()

UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/analyze_vehicle")
def analyze_vehicle(text: str = Form(...),vehicle_type: str = Form(None), image: UploadFile = File(...)):
    file_path=None
    try:
        print("\n--- API HIT ---")
         
        image.file.seek(0)
        status=detect_clean_or_damage(image)
        if status=='clean':
            return{"result":"No damage detected","status":"clean"}
        
        #save file
        image.file.seek(0)
        file_id = str(uuid.uuid4())
        file_path = os.path.join(UPLOAD_DIR, file_id + ".jpg")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        
        #Run Yolo post saving 
        detections = detect_damage_yolo(file_path)
        if len(detections) == 0:
            print("YOLO found no damage → fallback to classifier")
            best_detection = None
        else:
            best_detection = detections[0]

        

        vehicle_type_input=vehicle_type.strip() if vehicle_type else None

        if vehicle_type_input:
            final_vehicle=vehicle_type_input
            vehicle_conf=1.0  #user_provided
        else:
            final_vehicle,vehicle_conf=detect_vehicle(file_path)

        #  Pass file_path
        damage_type = detect_damage_type(file_path)

        damage_label=damage_type["label"]
        damage_conf=damage_type["confidence"]

        if best_detection:
            bbox = best_detection["bbox"]
            damage_info = analyze_damage_depth(file_path, bbox=bbox)
        else:
            damage_info = analyze_damage_depth(file_path)
        
        raw_severity = damage_info.get("result", "unknown")
        
        if raw_severity == "Depth error":
            severity = "Unknown"
        elif "Severe" in raw_severity:
            severity = "High"
        elif "Moderate" in raw_severity:
            severity = "Medium"
        else:
            severity = "Low"
        
        if severity == "High":
            priority = "High"
        elif severity == "Medium":
            priority = "Medium"
        elif severity=="Unknown":
            priority = "Normal"
        else:
            priority ="Low"

        if damage_label == "no_damage":
            action = "No action needed"
        else:
            action = "Inspection recommended" if severity == "Low" else "Repair required"
        
       
        customer_intent = detect_intent(text)

        if severity=="High":
            recommended_intent="repair"
        elif severity=="Medium":
            recommended_intent="repair"
        else:
            recommended_intent=customer_intent

        service_request = create_service_request(
            final_vehicle, damage_label, customer_intent, severity,priority
        )
        
        severity_signal=damage_info.get("severity_signal","unknown")

        if severity_signal == "hybrid":
            primary_source = "gradcam"
            sources = ["gradcam", "depth"]

        elif severity_signal == "depth-driven":
            primary_source = "depth"
            sources = ["depth"]

        else:
            primary_source = "depth"
            sources = ["depth"]

        

        return {
            "vehicle": {
                "type": final_vehicle,
                "confidence": vehicle_conf 
            },

            "damage": {
                "detections": [
                {
                    "type": best_detection["label"] if best_detection else damage_label,
                    "confidence": best_detection["confidence"] if best_detection else damage_conf,
                    "bbox": best_detection["bbox"] if best_detection else None,
                    "area_ratio": best_detection.get("area_ratio") if best_detection else None,
                    "severity": severity,
                    "source": primary_source,
                    "sources":sources,
                    "visuals":{"gradcam_available":damage_info.get("heatmap") is not None,
                               "depth_available":True}
                }
                ],
                "overall_severity": severity
            },

            "intent": {
                "user_intent": customer_intent, 
                "recommended_intent":recommended_intent,
                "priority": priority
            },

            "service": {
                "recommended_action": action,
                "priority": priority
            },

            "metadata": service_request["metadata"]
        }

    except Exception as e:
        print("\n ERROR:", str(e))
        return {"error": str(e)}

    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
