from Notebooks import data_understanding
from Notebooks import pre_processing
from Notebooks import eda
from Notebooks import train_test_split
from Notebooks import model_training


def main():

    print("\n")
    print("*" * 60)
    print("       LINEAR REGRESSION MACHINE LEARNING PROJECT")
    print("*" * 60)

    # Step 1: Data Understanding
    df = data_understanding.run()

    # Step 2: Preprocessing
    X, y = pre_processing.run(df)

    # Step 3: Exploratory Data Analysis
    eda.run(df)

    # Step 4: Train Test Split
    X_train, X_test, y_train, y_test = (
        train_test_split.run(X, y)
    )

    # Step 5: Model Training and Evaluation
    model = model_training.run(
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\n" + "*" * 60)
    print("       PROJECT EXECUTION COMPLETED SUCCESSFULLY")
    print("*" * 60)


if __name__ == "__main__":
    main()