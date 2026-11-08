import pandas as pd

df = pd.read_csv("human_rights_links-2.csv")

print("--- Dataset Audit Results ---")
print(f"Total Records: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(f"\nMissing Values:\n{df.isnull().sum()}")

duplicates = df[df.duplicated(subset=['Title'], keep=False)]
print(f"\nDuplicate Titles Count: {len(duplicates)}")
if not duplicates.empty:
    print("\nSample Duplicate Titles:")
    print(duplicates[['Title', 'URL']].head(4)) 