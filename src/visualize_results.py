import pandas as pd
import matplotlib.pyplot as plt
from baseline import fit_baseline, evaluate_baseline

dataset = pd.read_csv("data/processed/dataset.csv")

train = dataset[dataset["Year"] <= 2022]
validation = dataset[dataset["Year"].isin([2023, 2024])]

baseline = fit_baseline(train)
baseline_log_loss, baseline_brier = evaluate_baseline(baseline, validation)

lr = pd.read_csv("results/lr_validation.csv").sort_values("LogLoss").iloc[0]
rf = pd.read_csv("results/rf_validation.csv").sort_values("LogLoss").iloc[0]
gb = pd.read_csv("results/gb_validation.csv").sort_values("LogLoss").iloc[0]

test = pd.read_csv("results/test_results.csv").set_index("Model")

validation_results = pd.DataFrame({
    "Model": [
        "Baseline",
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "LogLoss": [
        baseline_log_loss,
        lr["LogLoss"],
        rf["LogLoss"],
        gb["LogLoss"]
    ],
    "BrierScore": [
        baseline_brier,
        lr["BrierScore"],
        rf["BrierScore"],
        gb["BrierScore"]
    ]
}).set_index("Model")


def plot_results(metric, title, filename):

    comparison = pd.DataFrame({
        "Validacioni skup": validation_results[metric],
        "Test skup": test[metric]
    })

    comparison.plot(kind="bar", rot=0, figsize=(10, 6))

    plt.title(title)
    plt.ylabel(metric)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()


plot_results("LogLoss", "Poredjenje modela - Log Loss", "results/log_loss.png")
plot_results("BrierScore", "Poredjenje modela - Brier Score", "results/brier_score.png")