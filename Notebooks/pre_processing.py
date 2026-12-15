def run(df):

    print("\n" + "=" * 60)
    print("2. DATA PREPROCESSING")
    print("=" * 60)

    # Check required columns
    required_columns = ["YearsExperience", "Salary"]

    if not all(col in df.columns for col in required_columns):
        raise ValueError("Required dataset columns are missing.")

    if df[required_columns].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    # Independent variable
    X = df[["YearsExperience"]]

    # Dependent variable
    y = df["Salary"]

    print("\nIndependent Variable (X):")
    print(X.head())

    print("\nDependent Variable (y):")
    print(y.head())

    print("\nFeature Shape:", X.shape)
    print("Target Shape:", y.shape)

    return X, y


if __name__ == "__main__":
    from data_understanding import run as load_data
    df = load_data()
    run(df)