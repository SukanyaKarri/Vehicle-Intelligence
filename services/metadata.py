import pandas as pd

df = pd.read_csv("data/metadata/CAR DETAILS FROM CAR DEKHO.csv")
print(df.columns)


def classify_vehicle_type(name):
    name = str(name).lower()

    if any(x in name for x in ["xuv", "scorpio", "suv", "creta", 
                                 "fortuner", "safari", "compass"]):
        return "SUV"
    elif any(x in name for x in ["city", "verna", "swift", "i20", 
                                   "sedan", "dzire", "amaze"]):
        return "Sedan"
    elif any(x in name for x in ["bike", "motorcycle", "pulsar", 
                                   "apache", "duke"]):
        return "Motorcycle"
    else:
        return "Car"
    

def get_metadata(final_vehicle, report):

    # ---- VEHICLE TYPE SAFE ----
    if isinstance(final_vehicle, dict):
        vehicle_type = final_vehicle.get("type", "Car")
    else:
        vehicle_type = final_vehicle or "Car"

    vehicle_type = str(vehicle_type).lower()

    cost = report.get("estimated_cost", 0)
    
    if len(filtered)<5:
        filtered = df.copy()

    # ---- VEHICLE CLASSIFICATION ----
    filtered["vehicle_class"] = filtered["name"].apply(classify_vehicle_type)

    # ---- VEHICLE FILTER (SAFE) ----
    vehicle_filtered = filtered[
        filtered["vehicle_class"].str.lower().str.contains(vehicle_type)
    ]

    if len(vehicle_filtered) > 0:
        filtered = vehicle_filtered

    # ---- COST-AWARE FILTER ----
    if cost > 30000:
        cost_filtered = filtered[filtered["selling_price"] > 300000]
    elif cost > 10000:
        cost_filtered = filtered[
            (filtered["selling_price"] > 100000) &
            (filtered["selling_price"] <= 300000)
        ]
    else:
        cost_filtered = filtered[filtered["selling_price"] <= 100000]

    if len(cost_filtered) > 0:
        filtered = cost_filtered

    # ---- YEAR RELEVANCE ----
    if cost > 20000:
        year_filtered = filtered[filtered["year"] > 2015]
        if len(year_filtered) > 0:
            filtered = year_filtered

   
    # ---- FINAL OUTPUT (AGGREGATED, NOT RANDOM) ----
    return {
        "fuel": filtered["fuel"].mode()[0],
        "year": int(filtered["year"].median()),
        "selling_price": float(filtered["selling_price"].median()),
    }