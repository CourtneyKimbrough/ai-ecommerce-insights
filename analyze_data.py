import pandas as pd

df = pd.read_csv('digital_listings_cleaned.csv')
print(df.info())
print(df.describe())
print(df.head())
