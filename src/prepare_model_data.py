import pandas as pd
from sklearn.preprocessing import StandardScaler

#numericki atributi
numeric_features = [
    "GridPosition",
    "FP1GapPercent",
    "FP2GapPercent",
    "FP3GapPercent",
    "QualifyingGapPercent",
    "RacePaceGap",
    "AvgFinishLast5",
    "SeasonWinRate",
    "DNFRate",
    "TrackAvgFinish"
]

categorical_features = ["Team", "Circuit"]

team_mapping = {                #mapiramo timovi koji su menjali ime tima od 2018 do 2025
    "Renault": "Alpine",

    "Toro Rosso": "Racing Bulls",
    "AlphaTauri": "Racing Bulls",
    "RB": "Racing Bulls",

    "Force India": "Aston Martin",
    "Racing Point": "Aston Martin",

    "Alfa Romeo Racing": "Sauber",
    "Alfa Romeo": "Sauber",
    "Kick Sauber": "Sauber",
    "Audi": "Sauber"
}

features = numeric_features + categorical_features

def calculate_fill_values(train):

    fill_values = train[numeric_features].median()
    fill_values["GridPosition"] = 21

    return fill_values

def fill_missing_values(dataset, fill_values):

    dataset = dataset.copy()
    dataset[numeric_features] = dataset[numeric_features].fillna(fill_values)

    return dataset

def encode_categorical(dataset):        #kategoricke atribute (team i circut) pretvaramo u binarne kolone

    x = dataset[features].copy()
    x["Team"] = x["Team"].replace(team_mapping)
    x = pd.get_dummies(x,columns=categorical_features,dtype=int)

    return x

def fit_scaler(x_train):    #racunamo srednju vrednost i standardnu devijaciju za svaki od deset numerickih atributa trening skupa

    scaler = StandardScaler()
    scaler.fit(x_train[numeric_features])

    return scaler

def standardize_data(dataset, scaler):              #primenjuje formulu standardizacije

    dataset = dataset.copy()
    dataset[numeric_features] = scaler.transform(dataset[numeric_features])

    return dataset
if __name__ == "__main__":

    dataset = pd.read_csv("data/processed/dataset.csv")

    train = dataset[dataset["Year"] <= 2022].copy()
    validation = dataset[(dataset["Year"] == 2023) | (dataset["Year"] == 2024)].copy()

    fill_values = calculate_fill_values(train)
    train_fixed = fill_missing_values(train, fill_values)
    validation_fixed = fill_missing_values(validation, fill_values)

    x_train = encode_categorical(train_fixed)

    x_validation = encode_categorical(validation_fixed)
    x_validation = x_validation.reindex(columns=x_train.columns,fill_value=0)

    y_train = train_fixed["Winner"]
    y_validation = validation_fixed["Winner"]

    scaler = fit_scaler(x_train)

    x_train_scaled = standardize_data(x_train, scaler)
    x_validation_scaled = standardize_data(x_validation, scaler)

    print("\nSrednje vrednosti:")
    print(x_train_scaled[numeric_features].mean().round(4))

    print("\nStandardne devijacije:")
    print(x_train_scaled[numeric_features].std(ddof=0).round(4))