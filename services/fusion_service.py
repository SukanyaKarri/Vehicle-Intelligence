from services.mock_metadata_enrichment import get_metadata

def create_service_request(final_vehicle, damage_label, customer_intent, severity, priority):

    metadata = get_metadata(final_vehicle)

    return {
        "vehicle_type": final_vehicle,
        "detected_damage": damage_label,
        "customer_intent": customer_intent,
        "severity": severity,
        "service_priority": priority,
        "metadata": metadata
    }