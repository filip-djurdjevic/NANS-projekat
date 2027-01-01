import pandas as pd
from evaluation import calculate_log_loss, calculate_brier_score
import numpy as np

def fit_baseline(train):        #treniranje modela

    train = train.copy()
    train["GridPosition"] = train["GridPosition"].fillna(21)    #popunjavamo nedostajuce vrednosti startne vrednosti kao da su krenuli 21.

    statistics = train.groupby("GridPosition")["Winner"].agg(["count", "sum"])
    statistics = statistics.rename(columns={"count": "Starts","sum": "Wins"})

    statistics["Probability"] = (                   #dodajemo jednu zamisljenu pobedu i jednu zamisljenu nepobedu da bi dali sansu svim vozacima
        (statistics["Wins"] + 1) /
        (statistics["Starts"] + 2)
    )

    return statistics

def predict_baseline(baseline, race):       #predvidjamo za jednu konkretnu trku

    race = race.copy()

    race["GridPosition"] = race["GridPosition"].fillna(21)
    race["Probability"] = race["GridPosition"].map(baseline["Probability"])
    race["Probability"] = (race["Probability"] / race["Probability"].sum())

    return race

def evaluate_baseline(baseline, dataset):           #evaluacija modela baseline na skupu dataset

    races = dataset[["Year", "Round"]].drop_duplicates()

    log_losses = []
    brier_scores = []

    for year, round_number in races.itertuples(index=False, name=None):

        race = dataset[(dataset["Year"] == year) & (dataset["Round"] == round_number)]

        prediction = predict_baseline(baseline, race)
        log_losses.append(calculate_log_loss(prediction))
        brier_scores.append(calculate_brier_score(prediction))

    return np.mean(log_losses), np.mean(brier_scores)

if __name__ == "__main__":

    dataset = pd.read_csv("data/processed/dataset.csv")
    train = dataset[dataset["Year"] <= 2022].copy()

    validation = dataset[(dataset["Year"] == 2023) | (dataset["Year"] == 2024)].copy()
    baseline = fit_baseline(train)
    log_loss, brier_score = evaluate_baseline(baseline, validation)

    print("BASELINE - VALIDACIONI SKUP")
    print("Log Loss:", log_loss)
    print("Brier Score:", brier_score)