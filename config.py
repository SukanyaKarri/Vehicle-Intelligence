# ===== SEVERITY FUSION WEIGHTS =====

fusion_weights = {
    "base":          0.22,  # trust CNN label most
    "severity_conf": 0.20,  # CNN confidence # frm 0.22 to 0.20
    "depth":         0.19,  # depth (now properly normalized to 5000)
    "yolo_conf":     0.07,  # reduce — fallback always 0.5, unreliable
    "type_weight":   0.15,  # damage type floor is useful #0.13 to 0.15
    "label_conf":    0.07,   # minor signal
    "area":          0.12     #sum of all shld match to 1 
}


# ===== DEPTH NORMALIZATION =====
##depth_normalizer = 800.0
depth_normalizer = 5000.0


# ===== SEVERITY THRESHOLDS =====
severity_thresholds = {
    "minor": 0.35,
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
    "crack": 0.6,
    "glass shatter": 0.8,
    "lamp broken": 0.7,
    "tire flat": 0.9
}