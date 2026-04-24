def generate_damage_report(vehicle, overall_severity, intent, 
                           cost,parts,insurance,priority,damage_count,
                           damage_types,avg_severity_conf,accident_flag):
   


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
        "recommended_action": ("Immediate repair required"
        if overall_severity == "severe"
        else "Schedule inspection"),
        "insurance_advice": insurance,
        "cause":cause
    }

    return report 