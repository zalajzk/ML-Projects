from sklearn.model_selection import train_test_split


def run(X, y):

    print("\n" + "=" * 60)
    print("4. TRAIN TEST SPLIT")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nTraining Feature Shape:", X_train.shape)
    print("Testing Feature Shape:", X_test.shape)

    print("\nTraining Target Shape:", y_train.shape)
    print("Testing Target Shape:", y_test.shape)

    print("\nTraining Data:")
    print(X_train.head())

    print("\nTesting Data:")
    print(X_test.head())

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    from data_understanding import run as load_data
    from preprocessing import run as prepare_data

    df = load_data()
    X, y = prepare_data(df)
    run(X, y)