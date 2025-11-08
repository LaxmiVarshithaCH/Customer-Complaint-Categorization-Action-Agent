import pandas as pd

INPUT_FILE = "datasets/merged_dataset2.csv"
df = pd.read_csv(INPUT_FILE)

print("=== Dataset Info ===")
print(df.info())
print("\n=== First 10 rows ===")
print(df.head(10))
print("\n=== Summary Statistics ===")
print(df.describe(include='all'))
print("\n=== Missing Values ===")
print(df.isna().sum())
print("\n=== Unique Values per Column ===")
for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")

print("=== Category Distribution ===")
print(df['category'].value_counts())

print("\n=== Urgency Score Distribution ===")
print(df['urgency_score'].value_counts())

print("\n=== Sentiment Distribution ===")
print(df['sentiment'].value_counts())

print("\n=== Missing Keywords Count ===")
print(df['keywords'].isna().sum())