"""Feature engineering used by the Task 2 notebook (kept in a module so the saved model can be loaded anywhere)."""
import numpy as np
import pandas as pd

# approximate (latitude, longitude) of major California cities
CITIES = {"LA": (34.05, -118.24), "SF": (37.77, -122.42), "SD": (32.72, -117.16), "SJ": (37.34, -121.89)}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the 8 raw California-housing columns plus 8 engineered features."""
    d = df.copy()
    d["BedroomRatio"] = d["AveBedrms"] / d["AveRooms"]          # share of rooms that are bedrooms
    d["RoomsPerPerson"] = d["AveRooms"] / d["AveOccup"]          # living space per person
    d["LogPopulation"] = np.log1p(d["Population"])               # tame the long right tail
    for name, (lat, lon) in CITIES.items():                      # distance (in degrees) to big cities
        d[f"Dist_{name}"] = np.sqrt((d["Latitude"] - lat) ** 2 + (d["Longitude"] - lon) ** 2)
    d["DistNearestCity"] = d[[f"Dist_{n}" for n in CITIES]].min(axis=1)
    return d
