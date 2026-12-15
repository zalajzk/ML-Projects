import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def run(X_train, X_test, y_train, y_test):

    print("\n" + "=" * 60)
    print("5. LINEAR REGRESSION MODEL TRAINING")
    print("=" * 60)

    # Create the model
    model = LinearRegression()

    # Train the model
    print("\nTraining the model...")

    model.fit(X_train, y_train)

    print("Model training completed successfully!")

    # Model parameters
    print("\nModel Intercept:")
    print(model.intercept_)

    print("\nModel Coefficient:")
    print(model.coef_[0])

    # Predictions
    y_pred = model.predict(X_test)

    print("\nPredictions:")
    print(y_pred)

    # Compare actual and predicted values
    results = pd.DataFrame({
        "Actual Salary": y_test.values,
        "Predicted Salary": y_pred
    })

    print("\nActual vs Predicted Salary:")
    print(results)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    print(f"\nMean Absolute Error (MAE): {mae:.2f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

    # Regression line
    x_line = np.linspace(
        X_train["YearsExperience"].min(),
        X_train["YearsExperience"].max(),
        100
    )

    x_line_df = pd.DataFrame({
        "YearsExperience": x_line
    })

    y_line = model.predict(x_line_df)

    plt.figure(figsize=(9, 6))

    plt.scatter(
        X_train["YearsExperience"],
        y_train,
        color="blue",
        label="Training Data"
    )

    plt.scatter(
        X_test["YearsExperience"],
        y_test,
        color="green",
        label="Testing Data"
    )

    plt.plot(
        x_line,
        y_line,
        color="red",
        label="Regression Line"
    )

    plt.title("Linear Regression: Experience vs Salary")
    plt.xlabel("Years of Experience")
    plt.ylabel("Salary")
    plt.legend()
    plt.grid(True)
    plt.show()

    # New prediction
    new_employee = pd.DataFrame({
        "YearsExperience": [5.0]
    })

    predicted_salary = model.predict(new_employee)

    print("\n" + "=" * 60)
    print("NEW EMPLOYEE SALARY PREDICTION")
    print("=" * 60)

    print("Years of Experience: 5")
    print(f"Predicted Salary: {predicted_salary[0]:.2f}")

    return model


if __name__ == "__main__":
    from data_understanding import run as load_data
    from preprocessing import run as prepare_data
    from train_test_split_step import run as split_data

    df = load_data()
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    run(X_train, X_test, y_train, y_test)