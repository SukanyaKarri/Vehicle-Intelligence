import pandas as pd

df = pd.read_csv("data/metadata/CAR DETAILS FROM CAR DEKHO.csv")
print(df.columns)


def classify_vehicle_type(name):
    name = str(name).lower()

    if any(x in name for x in ["xuv", "scorpio", "suv", "creta", "fortuner"]):
        return "SUV"
    elif any(x in name for x in ["city", "verna", "swift", "i20"]):
        return "Sedan/Hatchback"
    else:
        return "Car"


def get_metadata(final_vehicle, report):

    filtered = df.copy()

    # ---- COST BASED FILTER ----
    cost = report.get("estimated_cost", 0)

    if cost > 20000:
        filtered = filtered[filtered["selling_price"] > 100000]
    else:
        filtered = filtered[filtered["selling_price"] <= 100000]

    # fallback
    if len(filtered) == 0:
        filtered = df

    avg_price = filtered["selling_price"].median()
    avg_year = int(filtered["year"].median())

    fuel = filtered["fuel"].mode()[0] if not filtered["fuel"].mode().empty else "Petrol"
    owner = filtered["owner"].mode()[0] if not filtered["owner"].mode().empty else "First Owner"


    return {
    "fuel": fuel,
    "year": avg_year,
    "selling_price": float(avg_price),
    "owner": owner
}