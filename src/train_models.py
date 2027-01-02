import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from prepare_model_data import *
from evaluation import calculate_log_loss, calculate_brier_score
from baseline import fit_baseline, evaluate_baseline
import joblib
from pathlib import Path

def fit_logistic_regression(x_train, y_train, c=1):

    model = LogisticRegression(alpha=1/c, max_iter=1000)
    model.fit(x_train, y_train)

    return model


def fit_random_forest(x_train, y_train, max_depth=None, min_samples_leaf=2):

    model = RandomForestClassifier(n_estimators=100, max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=42)
    model.fit(x_train, y_train)

    return model


def fit_gradient_boosting(x_train, y_train, max_depth=3, learning_rate=0.1):

    model = GradientBoostingClassifier(n_estimators=100, max_depth=max_depth, learning_rate=learning_rate, random_state=42)
    model.fit(x_train, y_train)

    return model


def predict_model(model, x, dataset):

    prediction = dataset.copy()

    probabilities = model.predict_proba(x)[:, 1]
    probabilities = np.maximum(probabilities, 1e-12)

    prediction["Probability"] = probabilities

    race_sums = prediction.groupby(["Year", "Round"])["Probability"].transform("sum")

    prediction["Probability"] = prediction["Probability"] / race_sums

    return prediction


def evaluate_model(prediction):

    log_losses = []
    brier_scores = []

    for _, race in prediction.groupby(["Year", "Round"]):

        log_losses.append(calculate_log_loss(race))
        brier_scores.append(calculate_brier_score(race))

    return np.mean(log_losses), np.mean(brier_scores)


if __name__ == "__main__":

    dataset = pd.read_csv("data/processed/dataset.csv")

    train = dataset[dataset["Year"] <= 2022].copy()

    validation = dataset[
        (dataset["Year"] == 2023) |
        (dataset["Year"] == 2024)
    ].copy()

    # Popunjavanje nedostajucih vrednosti
    fill_values = calculate_fill_values(train)

    train_fixed = fill_missing_values(train, fill_values)
    validation_fixed = fill_missing_values(validation, fill_values)

    # One-Hot Encoding
    x_train = encode_categorical(train_fixed)

    x_validation = encode_categorical(validation_fixed)
    x_validation = x_validation.reindex(columns=x_train.columns,fill_value=0)

    y_train = train_fixed["Winner"]

    # Standardizacija
    scaler = fit_scaler(x_train)

    x_train_scaled = standardize_data(x_train, scaler)
    x_validation_scaled = standardize_data(x_validation, scaler)

    # LOGISTIC REGRESSION

    c_values = [0.01, 0.1, 1, 10, 100]
    lr_results = []

    for c in c_values:

        model = fit_logistic_regression(x_train_scaled, y_train, c)
        prediction = predict_model(model, x_validation_scaled, validation)
        log_loss, brier_score = evaluate_model(prediction)

        lr_results.append({
            "C": c,
            "LogLoss": log_loss,
            "BrierScore": brier_score
        })

    lr_results = pd.DataFrame(lr_results).sort_values("LogLoss")

    best_c = lr_results["C"].iloc[0]

    print("REZULTATI LOGISTICKE REGRESIJE")
    print(lr_results.to_string(index=False))
    print("\nNajbolja vrednost C:", best_c)

    # RANDOM FOREST

    max_depth_values = [3, 5, None]
    min_samples_leaf_values = [2, 5, 10]

    rf_results = []
    best_rf_log_loss = float("inf")

    for depth in max_depth_values:
        for leaf in min_samples_leaf_values:

            rf_model = fit_random_forest(x_train, y_train, depth, leaf)
            rf_prediction = predict_model(rf_model, x_validation, validation)
            rf_log_loss, rf_brier_score = evaluate_model(rf_prediction)

            rf_results.append({
                "MaxDepth": depth,
                "MinSamplesLeaf": leaf,
                "LogLoss": rf_log_loss,
                "BrierScore": rf_brier_score
            })

            if rf_log_loss < best_rf_log_loss:

                best_rf_log_loss = rf_log_loss
                best_rf_model = rf_model

                best_rf_params = {
                    "max_depth": depth,
                    "min_samples_leaf": leaf
                }

    rf_results = pd.DataFrame(rf_results).sort_values("LogLoss")

    print("\nREZULTATI RANDOM FOREST MODELA")
    print(rf_results.to_string(index=False))
    print("\nNajbolji hiperparametri:", best_rf_params)

    # GRADIENT BOOSTING

    gb_depth_values = [1, 2, 3]
    learning_rate_values = [0.03, 0.1, 0.2]

    gb_results = []
    best_gb_log_loss = float("inf")

    for depth in gb_depth_values:
        for rate in learning_rate_values:

            gb_model = fit_gradient_boosting(x_train, y_train, depth, rate)
            gb_prediction = predict_model(gb_model, x_validation, validation)
            gb_log_loss, gb_brier_score = evaluate_model(gb_prediction)

            gb_results.append({
                "MaxDepth": depth,
                "LearningRate": rate,
                "LogLoss": gb_log_loss,
                "BrierScore": gb_brier_score
            })

            if gb_log_loss < best_gb_log_loss:

                best_gb_log_loss = gb_log_loss
                best_gb_model = gb_model

                best_gb_params = {
                    "max_depth": depth,
                    "learning_rate": rate
                }

    gb_results = pd.DataFrame(gb_results).sort_values("LogLoss")

    print("\nREZULTATI GRADIENT BOOSTING MODELA")
    print(gb_results.to_string(index=False))
    print("\nNajbolji hiperparametri:", best_gb_params)

    # Priprema test skupa

    test = dataset[dataset["Year"] == 2025].copy()
    test_fixed = fill_missing_values(test, fill_values)

    x_test = encode_categorical(test_fixed)
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0)
    x_test_scaled = standardize_data(x_test, scaler)

    # LOGISTIC REGRESSION

    best_lr_model = fit_logistic_regression(x_train_scaled, y_train, best_c)
    lr_prediction = predict_model(best_lr_model, x_test_scaled, test)
    lr_log_loss, lr_brier_score = evaluate_model(lr_prediction)

    # RANDOM FOREST

    rf_prediction = predict_model(best_rf_model, x_test, test)
    rf_log_loss, rf_brier_score = evaluate_model(rf_prediction)


    # GRADIENT BOOSTING

    gb_prediction = predict_model(best_gb_model, x_test, test)
    gb_log_loss, gb_brier_score = evaluate_model(gb_prediction)

    # BASELINE

    baseline = fit_baseline(train)
    baseline_log_loss, baseline_brier_score = evaluate_baseline(baseline, test)


    test_results = pd.DataFrame({
        "Model": [
            "Baseline",
            "Logistic Regression",
            "Random Forest",
            "Gradient Boosting"
        ],
        "LogLoss": [
            baseline_log_loss,
            lr_log_loss,
            rf_log_loss,
            gb_log_loss
        ],
        "BrierScore": [
            baseline_brier_score,
            lr_brier_score,
            rf_brier_score,
            gb_brier_score
        ]
    })

    print("\nREZULTATI NA TEST SKUPU")
    print(test_results.to_string(index=False))


    # Cuvanje najboljeg modela

    Path("models").mkdir(exist_ok=True)

    model_data = {
        "model": best_gb_model,
        "fill_values": fill_values,
        "columns": x_train.columns.tolist()
    }

    joblib.dump(model_data, "models/gradient_boosting.joblib")

    # Cuvanje rezultata

    Path("results").mkdir(exist_ok=True)

    lr_results.to_csv("results/lr_validation.csv", index=False)
    rf_results.to_csv("results/rf_validation.csv", index=False)
    gb_results.to_csv("results/gb_validation.csv", index=False)

    test_results.to_csv("results/test_results.csv", index=False)


    