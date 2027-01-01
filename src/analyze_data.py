import pandas as pd
import matplotlib.pyplot as plt
from utils_nans1 import check_for_missing_values, perfect_collinearity_assumption, plot_correlation_for_col

dataset = pd.read_csv("data/processed/dataset.csv")

train = dataset[dataset["Year"] <= 2022].copy()

#numericki atributi. Year i Round koristimo za identifikaciju trke i vremensku podelu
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

# Deskriptivna statistika
print("Dimenzije trening skupa:")
print(train.shape)

print(train[numeric_features].describe().T)

# Nedostajuce vrednosti
print("\nNedostajuce vrednosti:")
print(check_for_missing_values(train))

# Histogrami
train[numeric_features].hist(figsize=(16, 12), bins=30)
plt.tight_layout()
plt.show()

# Provera kolinearnosti
plt.figure(figsize=(13, 10))
print(perfect_collinearity_assumption(train[numeric_features]))

# Korelacija sa ciljnom promenljivom

plot_correlation_for_col(train[numeric_features + ["Winner"]],"Winner")

# Analiza nebalansiranih klasa
print(train["Winner"].value_counts())
print(train["Winner"].value_counts(normalize=True) * 100)

train["Winner"].value_counts().sort_index().plot(kind="bar")
plt.title("Raspodela ciljne promenljive")
plt.show()