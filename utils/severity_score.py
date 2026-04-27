import math
from config import fusion_weights, depth_normalizer
from config import type_weights_threshold

def compute_severity_score(
    severity_label,
    severity_conf,
    depth_score,
    yolo_conf,
    damage_type,
    label_conf,
    area_ratio   
):

    # Handle missing area
    if area_ratio is None:
        area_ratio = 0.05
        depth_score = depth_score * 0.5

    base_map = {"minor": 0.4, "moderate": 0.6, "severe": 0.8}
    base = base_map.get(severity_label, 0.4)

    # Log-normalized depth
    depth_norm = min(math.log1p(depth_score) / math.log1p(depth_normalizer), 1.0)

    # Area normalization
    area_norm = min(area_ratio, 1.0)

    #  dynamic effects
    severity_effect = base * (0.5 + 0.5 * severity_conf)
    depth_effect = depth_norm * (0.5 + 0.5 * area_norm)

    #  type influence scaled by confidence
    type_weight = type_weights_threshold.get(damage_type, 0.5) * label_conf #this * lable_conf is new add

    # base score
    score = (
        fusion_weights["base"] * severity_effect +
        fusion_weights["severity_conf"] * severity_conf +   # ADD THIS
        fusion_weights["depth"] * depth_effect +
        fusion_weights["yolo_conf"] * yolo_conf +
        fusion_weights["type_weight"] * type_weight +
        fusion_weights["label_conf"] * label_conf +
        fusion_weights["area"] * area_norm
    )

    # strong physical constraint
    area_gate = 0.6 + 0.4 * area_norm
    score = score * area_gate

    return score