import pandas as pd

# Load the events dataset
file_path = "data/events.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nUnique users:")
print(df["visitorid"].nunique())

print("\nUnique products:")
print(df["itemid"].nunique())

print("\nEvent types:")
print(df["event"].value_counts())