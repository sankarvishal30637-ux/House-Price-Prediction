
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

n = 1000

area = np.random.randint(400, 5000, n)
bedrooms = np.random.randint(1, 7, n)
bathrooms = np.random.randint(1, 6, n)
age = np.random.randint(0, 40, n)
parking = np.random.randint(0, 4, n)

location = np.random.choice(
    ["Prime", "Mid-Range", "Suburban"],
    n,
    p=[0.25, 0.45, 0.30]
)

location_bonus = {
    "Prime": 2500000,
    "Mid-Range": 1200000,
    "Suburban": 400000
}

price = (
    area * 4500
    + bedrooms * 350000
    + bathrooms * 250000
    + parking * 150000
    - age * 30000
    + np.array([location_bonus[x] for x in location])
    + np.random.normal(0, 500000, n)
)

df = pd.DataFrame({
    "area_sqft": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age,
    "parking": parking,
    "location_tier": location,
    "price": price.round(0)
})

Path("data").mkdir(exist_ok=True)

df.to_csv("data/housing.csv", index=False)

print("Housing dataset created successfully!")
print("\nFirst 5 records:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())
