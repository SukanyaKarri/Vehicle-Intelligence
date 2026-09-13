from fastapi import APIRouter, UploadFile, File, Form
import os, uuid, json
import cv2
from PIL import Image
import io


from models.vehicle_model      import detect_vehicle
from models.intent_model       import detect_intent
from models.binary_model       import detect_clean_or_damage
from models.yolo_damage_model  import detect_damage_yolo
from models.severity_model     import predict_severity
from models.damage_model_type  import analyze_damage_depth,predict_damage_type
from services.metadata         import get_metadata

from services.llm_explainer       import generate_explanation
from utils.cost_estimator      import estimate_repair_cost
from utils.part_mapper         import map_damage_to_parts
from utils.insurance_advisor   import insurance_advice
from services.report_generator    import generate_damage_report
from utils.severity_score       import compute_severity_score

from config import label_conf_threshold, area_rules,severity_thresholds

router = APIRouter()

UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)



@router.post("/analyze_vehicle")
def analyze_vehicle(
    text:         str        = Form(...),
    vehicle_type: str        = Form(None),
    image:        UploadFile = File(...),
):
    file_path = None

    try:
        print("\n--- API HIT ---")

        # ===== 1. SAVE IMAGE =====
        image.file.seek(0)
        file_id   = str(uuid.uuid4())
        file_path = os.path.join(UPLOAD_DIR, file_id + ".jpg")


        image_bytes = image.file.read()

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        img.save(file_path, format="JPEG")



        # ===== 2. BINARY + YOLO (run both always) =====
        status     = detect_clean_or_damage(file_path)
        detections = detect_damage_yolo(file_path)

        print("BINARY STATUS:", status)
        print("YOLO DETECTIONS:", len(detections))

        # ===== 3. VEHICLE =====
        vehicle_type_input = vehicle_type.strip() if vehicle_type else None

        #Valid = ["car", "suv", "truck", "bike"]
        
        if vehicle_type_input and vehicle_type_input.lower() :
            final_vehicle = vehicle_type_input
            vehicle_conf  = 1.0
        else:
            final_vehicle, vehicle_conf = detect_vehicle(file_path)

        image_cv = cv2.imread(file_path)

        # ===== 4. CLEAN — only if BOTH agree =====
        if status == "clean" and not detections:
            report = {
                "estimated_cost":   0,
                "overall_severity": "none",
                "damage_summary":   []
            }
            metadata = get_metadata(final_vehicle, report)

            car_value = metadata["selling_price"]
            report["total_loss_risk"] = False
            report["loss_ratio"] = 0
            
            return {
                "vehicle":  {"type": final_vehicle, "confidence": vehicle_conf},
                "status":   "clean",
                "message":  "No damage detected",
                "metadata": metadata
            }

        # ===== 5. YOLO  =====
        if not detections:
            print(" YOLO missed → using CNN fallback")

            damage_type, _ = predict_damage_type(file_path)

            detections = [{
                "bbox": [0, 0, image_cv.shape[1], image_cv.shape[0]],
                "confidence": 0.5,
                "label": damage_type, 
                #"area_ratio": 0.5  
            }]

        # ===== 6. PROCESS EACH DETECTION =====
        os.makedirs("outputs/original", exist_ok=True)
        os.makedirs("outputs/yolo_detections", exist_ok=True)
        os.makedirs("outputs/overlay", exist_ok=True)
        os.makedirs("outputs/gradcam", exist_ok=True)

        results = []

        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox"])
            
            crop = image_cv[y1:y2, x1:x2]

            if crop is None or crop.size == 0:
                crop = image_cv  # fallback full image

            label, label_conf = predict_damage_type(crop)
            
            det["yolo_label"] = det["label"]
            if label_conf < label_conf_threshold:
                det["label"] = det.get("yolo_label", label)  # fallback
            else:
                det["label"] = label
            
            det["label_confidence"] = round(label_conf, 3)
            print(f"[LABEL CONF] {det['label']} → {label_conf:.3f}")

            
            # ── CNN severity ──────
            severity_label, severity_conf = predict_severity(crop)

            # ── Depth + GradCAM ───────────────────────────────────
            depth_info  = analyze_damage_depth(file_path, bbox=det["bbox"])
            overlay     = depth_info.get("overlay")
            mask        = depth_info.get("mask")
            depth_score = depth_info.get("depth_score", 0)
            heatmap     = depth_info.get("heatmap")

            # ── Save visuals ─────
            
            idx = len(results)

            overlay_path = f"outputs/overlay/{file_id}_overlay_{idx}.jpg"
            mask_path    = f"outputs/gradcam/{file_id}_mask_{idx}.jpg"

            if overlay is not None:
                cv2.imwrite(overlay_path, overlay)
            if mask is not None:
                cv2.imwrite(mask_path, mask)

            # ── Depth fusion (boost severity if high depth score) ─
            if "area_ratio" not in det or det["area_ratio"] is None:
                det["area_ratio"] = 0.05

            score = compute_severity_score(
                severity_label,
                severity_conf,
                depth_score,
                det["confidence"],
                det["label"],
                det["label_confidence"],
                det.get("area_ratio",0)  
            )

            if score < severity_thresholds["minor"]:
                final_severity = "minor"
            elif score < severity_thresholds["moderate"]:
                final_severity = "moderate"
            else:
                final_severity = "severe"
            
            print(f"[FUSION] {det['label']} → score={score:.3f}")

            # ── Rule-based safety override ─────
            area   = det.get("area_ratio", 0)
            label  = det["label"]

            if label in area_rules:
                rules=area_rules[label]
                if "minor" in rules and area <rules["minor"]:
                    final_severity = "minor"
                elif "moderate" in rules and area <rules["moderate"]:
                    final_severity = "moderate"
                # else keep whatever fusion decided

            if label == "crack" and area < 0.05:
                final_severity = "minor"
            if label == "smash":
                final_severity = "severe"

            entry=({
                "type":                det["label"],
                "confidence":          det["confidence"],
                "bbox":                det["bbox"],
                "area_ratio":          det.get("area_ratio"),
                "severity":            final_severity,
                "severity_confidence": round(severity_conf, 3),
                "depth_score":         round(depth_score, 2),
                "visuals": {
                    "gradcam_available": heatmap is not None,
                    "depth_available":   depth_info.get("depth") is not None,
                    "overlay_path":      overlay_path,
                    "mask_path":         mask_path,}
                
            })

            # 1. Safety note
            if entry["type"] == "lamp broken":
                entry["note"] = "Safety-critical component — verify manually"

            # 2. Low confidence warning
            if entry["confidence"] < 0.3:
                entry["warning"] = "Low confidence detection"

            results.append(entry)

        # ===== 7. AGGREGATE =====
        damage_count         = len(results)
        damage_types         = [r["type"] for r in results]
        severity_confidences = [r.get("severity_confidence", 0) for r in results]
        avg_severity_conf    = round(sum(severity_confidences) / max(damage_count, 1), 3)

        severity_order   = ["minor", "moderate", "severe"]
        
        # count by severity
        minor_count = sum(1 for r in results if r["severity"] == "minor")
        moderate_count = sum(1 for r in results if r["severity"] == "moderate")
        severe_count = sum(1 for r in results if r["severity"] == "severe")

        # base severity
        overall_severity = max(
            results, key=lambda x: severity_order.index(x["severity"])
        )["severity"]

        #  multi-damage upgrade logic
        if minor_count >= 4:
            overall_severity = "moderate"

        if moderate_count >= 2:
            overall_severity = "severe"

        
        cost      = estimate_repair_cost(results, overall_severity)
        parts     = map_damage_to_parts(results)
        insurance = insurance_advice(overall_severity, cost)

        
        # ── Accident flag ─────────────────────────────────────────
        accident_flag = damage_count >= 2 and overall_severity == "severe"
        if accident_flag:
            cost = int(cost * 2)

        
        
        # ── Prevention hint ───────────────────────────────────────
        if accident_flag:
            prevention = "Maintain safe distance and avoid high-speed collisions"
        elif "glass shatter" in damage_types:
            prevention = "Avoid impacts and maintain safe driving distance"
        elif overall_severity == "moderate":
            prevention = "Drive carefully and avoid minor impacts"
        else:
            prevention = "Regular inspection helps avoid surface damage"

        # ===== 8. INTENT =====
        customer_intent = detect_intent(text)

        if overall_severity in ["moderate", "severe"]:
            recommended_intent = "repair"
            priority           = "High"
        else:
            recommended_intent = customer_intent
            priority           = "Low"

        # ===== 9. REPORT =====
        report = generate_damage_report(
            final_vehicle,
            overall_severity,
            customer_intent,
            cost,
            parts,
            insurance,
            priority,
            damage_count,
            damage_types,
            avg_severity_conf,
            accident_flag,
        )

        metadata = get_metadata(final_vehicle, report)

        # ── Post-process summary ──────────────────────────────────
        base_summary = set(report["damage_summary"])
        if accident_flag:
            base_summary.add("collision damage")
            if "dent" in base_summary:
                base_summary.add("body deformation")

        report["damage_summary"]  = list(base_summary)
        report["damage_count"]    = damage_count
        report["accident_flag"]   = accident_flag
        report["prevention_hint"] = prevention

        explanation = generate_explanation(report)

        # ── Save outputs ──────────────────────────────────────────
        with open("outputs/report.json", "w") as f:
            json.dump(report, f, indent=4)

        bbox_img = image_cv.copy()
        for det in results:
            x1, y1, x2, y2 = det["bbox"]

            cv2.rectangle(bbox_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(bbox_img, det["type"], (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
        original_path   = f"outputs/original/{file_id}_original.jpg"
        detections_path = f"outputs/yolo_detections/{file_id}_detections.jpg"

        cv2.imwrite(original_path, image_cv)
        cv2.imwrite(detections_path, bbox_img)
                
        

        # ===== 10. RESPONSE =====
        return {
            "vehicle": {
                "type":       final_vehicle,
                "confidence": vehicle_conf,
            },
            "damage": {
                "detections":       results,
                "overall_severity": overall_severity,
            },
            "intent": {
                "user_intent":        customer_intent,
                "recommended_intent": recommended_intent,
                "priority":           priority,
            },
            "service": {
                "recommended_action": "Repair required" if overall_severity != "minor" else "Monitor",
                "priority":           priority,
            },
            "report":      report,
            "explanation": explanation,
            "metadata":    metadata,

            "images":{"original":original_path,
                 "detections":detections_path}
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        print("\n ERROR:", str(e))
        return {"error": str(e)}

    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)