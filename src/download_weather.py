import requests
import pandas as pd

lat = 0.507
lon = 101.447

url = "https://power.larc.nasa.gov/api/temporal/monthly/point"

params = {
    "parameters": "T2M,RH2M,PRECTOTCORR",
    "community": "AG",
    "longitude": lon,
    "latitude": lat,
    "start": 2005,
    "end": 2025,
    "format": "JSON"
}

print("Downloading weather data...")

response = requests.get(url, params=params)
data = response.json()

weather = data["properties"]["parameter"]
df = pd.DataFrame(weather)
df.index.name = "date"
df.reset_index(inplace=True)
df.to_csv("data/weather_raw.csv", index=False)

print("Weather data saved")