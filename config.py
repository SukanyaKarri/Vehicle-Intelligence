# ===== SEVERITY FUSION WEIGHTS =====
fusion_weights = {
    "base": 0.35,
    "severity_conf": 0.2,
    "depth": 0.25,
    "yolo_conf": 0.1,
    "type_weight": 0.1,
    "label_conf": 0.05,
}

# ===== DEPTH NORMALIZATION =====
depth_normalizer = 800.0

# ===== SEVERITY THRESHOLDS =====
severity_thresholds = {
    "minor": 0.4,
    "moderate": 0.65,
}

# ===== LABEL CONF THRESHOLD =====
label_conf_threshold = 0.6

# ===== AREA RULES =====
area_rules = {
    "scratch": {
        "minor": 0.10,
        "moderate": 0.25,
    },
    "crack": {
        "minor": 0.05,
    }
}

# ===== TYPE WEIGHTS =====
type_weights_threshold = {
    "scratch": 0.3,
    "dent": 0.5,
    "lamp broken": 0.7,
    "glass shatter": 0.9,
    "tire flat": 1.0
}