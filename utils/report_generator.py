def generate_damage_report(vehicle, damages, overall_severity, intent, priority):
    """
    vehicle: str
    damages: list of detections
    overall_severity: str
    intent: str
    priority: str
    """

    # ---- Damage summary ----
    damage_lines = []
    for d in damages:
        line = f"{d['type'].title()} ({d['severity']})"
        damage_lines.append(line)

    damage_summary = ", ".join(damage_lines)

    # ---- Cause (simple reasoning) ----
    if any(d["type"] in ["dent", "crack","lamp broken"] for d in damages):
        cause = "Likely impact or collision"
    elif any(d["type"] in ["scratch"] for d in damages):
        cause = "Surface-level friction or minor contact"
    elif any(d["type"] in ["tire flat"] for d in damages):
        cause = "Pressure loss or puncture"
    else:
        cause = "General wear or external damage"

    # ---- Recommendation ----
    if overall_severity == "severe":
        recommendation = "Immediate repair required"
    elif overall_severity == "moderate":
        recommendation = "Repair recommended soon"
    else:
        recommendation = "Monitor or minor repair"

    # ---- Build report ----
    report = {
        "vehicle": vehicle,
        "damage_summary": damage_summary,
        "overall_severity": overall_severity,
        "possible_cause": cause,
        "recommended_action": recommendation,
        "priority": priority,
        "user_intent": intent
    }

    return report