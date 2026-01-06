import os
import pandas as pd

def main():
    csv_path = os.path.join("data", "trec_gender_2022.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find CSV at: {csv_path}")

    df = pd.read_csv(csv_path)

    print("SUCCESS! Loaded dataset with", len(df), "rows.")
    print("\nColumns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())

if __name__ == "__main__":
    main()
