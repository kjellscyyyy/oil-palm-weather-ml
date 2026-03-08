import pandas as pd

df = pd.read_csv("data/weather_raw.csv")

df = df.rename(columns={
    "PRECTOTCORR": "rainfall",
    "RH2M": "humidity",
    "T2M": "temperature"
})


df.dropna(subset=["date"], inplace=True)

df["date"] = pd.to_datetime(df["date"], format="%Y%m", errors='coerce')

df.dropna(subset=["date"], inplace=True)

df.reset_index(drop=True, inplace=True)

df.to_csv("data/weather_clean.csv", index=False)

print(df.head())
print("Rows:", len(df))