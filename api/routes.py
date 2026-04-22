from fastapi import APIRouter, UploadFile, File, Form
import os, uuid, shutil,json
import cv2

from models.vehicle_model import detect_vehicle
from models.intent_model import detect_intent
from models.binary_model import detect_clean_or_damage
from models.yolo_damage_model import detect_damage_yolo
from models.severity_model import predict_severity
from models.damage_model_type import analyze_damage_depth
from services.fusion_service import create_service_request

from utils.llm_explainer import generate_explanation
from utils.cost_estimator import estimate_repair_cost
from utils.part_mapper import map_damage_to_parts
from utils.insurance_advisor import insurance_advice
from utils.report_generator import generate_damage_report

router = APIRouter()

UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/analyze_vehicle")
def analyze_vehicle(text: str = Form(...),vehicle_type: str = Form(None), image: UploadFile = File(...)):
    file_path = None

    try:
        print("\n--- API HIT ---")

        # ===== 1. Binary classifier =====
        image.file.seek(0)
        status = detect_clean_or_damage(image)

        if status == "clean":
            return {
                "result": "No damage detected",
                "status": "clean"
            }

        # ===== 2. Save image =====
        image.file.seek(0)
        file_id = str(uuid.uuid4())
        file_path = os.path.join(UPLOAD_DIR, file_id + ".jpg")

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

        vehicle_type_input=vehicle_type.strip() if vehicle_type else None 
        if vehicle_type_input: 
            final_vehicle=vehicle_type_input
            vehicle_conf=1.0                    #user_provided 
        else:
            final_vehicle,vehicle_conf=detect_vehicle(file_path)

        image_cv = cv2.imread(file_path)

        # ===== 3. YOLO detection =====
        detections = detect_damage_yolo(file_path)

        if not detections:
            return {"result": "No damage detected"}
        

        results = []

        # ===== 4. PROCESS EACH DAMAGE =====
        for det in detections:

            x1, y1, x2, y2 = map(int, det["bbox"])
            crop = image_cv[y1:y2, x1:x2]

            # ===== CNN SEVERITY =====
            severity_label, severity_conf = predict_severity(crop)

            # ===== DEPTH + GRADCAM =====
            depth_info = analyze_damage_depth(file_path, bbox=det["bbox"])

            depth_score = depth_info.get("depth_score", 0)
            heatmap = depth_info.get("heatmap")
            mask = depth_info.get("mask")
            overlay = depth_info.get("overlay")

            # ===== FUSION (SAFE + NON-BREAKING) =====
            severity_levels = ["minor", "moderate", "severe"]
            level_index = severity_levels.index(severity_label)

            if depth_score > 600 and level_index < 2:
                level_index += 1
            elif depth_score > 400 and level_index < 2:
                level_index += 1

            final_severity = severity_levels[level_index]

            # ===== APPEND RESULT =====
            results.append({
                "type": det["label"],
                "confidence": det["confidence"],
                "bbox": det["bbox"],
                "area_ratio": det.get("area_ratio"),

                "severity": final_severity,
                "severity_confidence": round(severity_conf, 3),
                "depth_score": round(depth_score, 2),

                "visuals": {
                    "gradcam_available": heatmap is not None,
                    "depth_available": depth_info.get("depth") is not None
                }
            })

        #new addition:
        damage_count = len(results)
        damage_types = [r["type"] for r in results]
        severity_confidences = [r.get("severity_confidence", 0) for r in results]
        avg_severity_conf = round(sum(severity_confidences) / max(len(severity_confidences), 1), 3)
        
        # ===== 5. OVERALL SEVERITY =====
        severity_order = ["minor", "moderate", "severe"]

        overall = max(results, key=lambda x: severity_order.index(x["severity"]))
        overall_severity = overall["severity"]

        cost = estimate_repair_cost(results, overall_severity)
        parts = map_damage_to_parts(results)
        insurance = insurance_advice(overall_severity, cost)
        
        accident_flag = False

        if damage_count >= 2 and overall_severity == "severe":
            accident_flag = True
        
        if accident_flag and damage_count>=2:
            cost *= 2
            cost = int(cost)
             
        
        if accident_flag:
            prevention = "Maintain safe distance and avoid high-speed collisions"
        elif overall_severity == "moderate":
            prevention = "Drive carefully and avoid minor impacts"
        else:
            prevention = "Regular inspection helps avoid surface damage"




        # ===== 6. INTENT =====
        customer_intent = detect_intent(text)

        if overall_severity in ["moderate", "severe"]:
            recommended_intent = "repair"
            priority = "High"
        else:
            recommended_intent = customer_intent
            priority = "Low"

        # ===== 7. SERVICE =====
        service_request = create_service_request(
            final_vehicle,
            [r["type"] for r in results],
            customer_intent,
            overall_severity,
            priority
        )

        
        report = generate_damage_report(final_vehicle,           #need to get this from vehicle type function
            results,
            overall_severity,
            customer_intent,
            cost,
            parts,
            insurance,
            priority,
            damage_count,
            damage_types,
            avg_severity_conf,
            accident_flag
        )

        # ===== 8. POST-PROCESS SUMMARY (SAFE) =====
        
        base_summary = set(report["damage_summary"])

        if accident_flag:
            base_summary.add("collision damage")

            if "dent" in base_summary:
                base_summary.add("body deformation")

        report["damage_summary"] = list(base_summary)
        report["damage_count"] = damage_count
        report["accident_flag"] = accident_flag
        report["prevention_hint"] = prevention


        explanation = generate_explanation(report)

        os.makedirs("outputs", exist_ok=True)

        with open("outputs/report.json", "w") as f:
            json.dump(report, f, indent=4)

        cv2.imwrite("outputs/original.jpg", image_cv)
        
        bbox_img = image_cv.copy()

        for det in results:
            x1, y1, x2, y2 = det["bbox"]
            label = det["type"]

            cv2.rectangle(bbox_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(bbox_img, label, (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        cv2.imwrite("outputs/detections.jpg", bbox_img)

            # ===== FINAL RESPONSE =====
        return {
                "vehicle": {
                    "confidence": vehicle_conf,
                    "type": final_vehicle
            },
            "damage": {
                    "detections": results,
                    "overall_severity": overall_severity
            },
            "intent": {
                "user_intent": customer_intent,
                "recommended_intent": recommended_intent,
                "priority": priority
            },
            "service": {
                "recommended_action": "Repair required" if overall_severity != "minor" else "Monitor",
                "priority": priority
        },
            "report": report, 
            
            "explanation": explanation,  
            "metadata": service_request["metadata"]
    }

    except Exception as e:
        print("\n ERROR:", str(e))
        return {"error": str(e)}

    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)