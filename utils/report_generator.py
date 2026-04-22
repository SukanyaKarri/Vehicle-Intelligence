def generate_damage_report(vehicle, damages, overall_severity, intent, 
                           cost,parts,insurance,priority,damage_count,damage_types,avg_severity_conf,accident_flag):
    """
    vehicle: str
    damages: list of detections
    overall_severity: str
    intent: str
    priority: str
    cost:int/float
    parts: str
    insurance : str
    """


    # ---- Cause (simple reasoning) ----
    
    if accident_flag:
        cause = "High-impact collision"

    elif "scratch" in damage_types:
        cause = "Surface friction or minor contact"

    elif "tire flat" in damage_types:
        cause = "Puncture or pressure loss"

    elif any(x in damage_types for x in ["dent", "crack", "lamp broken","glass shatter"]):
        cause = "Impact or external collision"

    else:
        cause = "External damage"



    # ---- Build report ----
    report = {
        "vehicle": vehicle,
        "damage_summary": damage_types,
        "damage_count":damage_count,
        "overall_severity":overall_severity,
        "severity_confidence": avg_severity_conf, 
        "intent": intent,
        "priority": priority,

        # NEW ADDITIONS
        "estimated_cost": cost,
        "affected_parts": parts,
        "recommended_action": "Immediate repair required",
        "insurance_advice": insurance,
        "cause":cause

        if overall_severity == "severe"
        else "Schedule inspection"
    }

    return report 