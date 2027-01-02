import pandas as pd
import joblib
from prepare_model_data import fill_missing_values, encode_categorical
from train_models import predict_model


if __name__ == "__main__":

    model_data = joblib.load("models/gradient_boosting.joblib")

    model = model_data["model"]
    fill_values = model_data["fill_values"]
    columns = model_data["columns"]

    print("1. Predikcija istorijske trke")
    print("2. Predikcija nove trke")

    choice = input("Izaberite opciju: ")

    if choice == "1":

        dataset = pd.read_csv("data/processed/dataset.csv")

        year = int(input("Unesite godinu: "))
        round_number = int(input("Unesite redni broj trke: "))

        race = dataset[(dataset["Year"] == year) & (dataset["Round"] == round_number)].copy()
        race = race.drop(columns=["Winner"])

    elif choice == "2":

        path = input("Unesite putanju do CSV fajla: ")
        race = pd.read_csv(path)

    else:

        print("Nepostojeca opcija.")
        exit()

    if race.empty:
        print("Nema podataka o trci.")
        exit()

    race_fixed = fill_missing_values(race, fill_values)

    x = encode_categorical(race_fixed)
    x = x.reindex(columns=columns, fill_value=0)

    prediction = predict_model(model, x, race)
    prediction = prediction.sort_values("Probability", ascending=False)
    prediction["WinProbability"] = prediction["Probability"] * 100

    print("\nPREDIKCIJA VEROVATNOCE POBEDE")
    print(prediction[["Driver", "Team", "WinProbability"]].to_string(index=False))