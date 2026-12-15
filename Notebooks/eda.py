import matplotlib.pyplot as plt
import seaborn as sns


def run(df):

    print("\n" + "=" * 60)
    print("3. EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Correlation
    correlation = df["YearsExperience"].corr(df["Salary"])

    print("\nCorrelation between Experience and Salary:")
    print(correlation)

    # Histograms
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    sns.histplot(df["YearsExperience"], kde=True)
    plt.title("Distribution of Years of Experience")
    plt.xlabel("Years of Experience")

    plt.subplot(1, 2, 2)
    sns.histplot(df["Salary"], kde=True)
    plt.title("Distribution of Salary")
    plt.xlabel("Salary")

    plt.tight_layout()
    plt.show()

    # Scatter plot
    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x="YearsExperience",
        y="Salary"
    )

    plt.title("Experience vs Salary")
    plt.xlabel("Years of Experience")
    plt.ylabel("Salary")
    plt.grid(True)
    plt.show()

    # Correlation heatmap
    plt.figure(figsize=(6, 4))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")
    plt.show()


if __name__ == "__main__":
    from data_understanding import run as load_data
    df = load_data()
    run(df)