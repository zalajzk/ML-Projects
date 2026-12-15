import pandas as pd
from pathlib import Path


def run():

    print("\n" + "=" * 60)
    print("1. DATA UNDERSTANDING")
    print("=" * 60)

    # Locate and load the dataset
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "datasets" / "Salary_Data.csv"

    df = pd.read_csv(data_path)

    print("\nFirst Five Rows:")
    print(df.head())

    print("\nDataset Shape:")
    print(df.shape)

    print("\nDataset Information:")
    df.info()

    print("\nStatistical Summary:")
    print(df.describe())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    return df


if __name__ == "__main__":
    run()