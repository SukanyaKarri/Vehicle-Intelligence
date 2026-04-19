import pandas as pd

# load once
df = pd.read_csv("data/metadata/CAR DETAILS FROM CAR DEKHO.csv") 
print(df.columns)

def get_metadata(final_vehicle):
    sample = df.sample(1).iloc[0]
    return {
            "fuel": sample["fuel"],
            "year": int(sample["year"]),
            "selling_price": float(sample["selling_price"]),
            "owner":sample.get("owner")
    }
    