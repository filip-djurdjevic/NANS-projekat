import pandas as pd
from pathlib import Path
import numpy as np

def clean_laps(laps):
    laps = laps.copy()

    laps = laps[laps["LapTimeSeconds"] > 0]
    laps = laps[laps["IsAccurate"].astype(str).str.lower() == "true"]
    laps = laps[laps["Deleted"].astype(str).str.lower() == "false"]

    laps = laps[laps["PitInTime"].isna()]
    laps = laps[laps["PitOutTime"].isna()]

    return laps

def calculate_session_gap(laps):
    laps = clean_laps(laps)

    best_times = laps.groupby("Driver")["LapTimeSeconds"].min()
    fastest_time = best_times.min()
    gaps = (best_times - fastest_time) / fastest_time * 100

    return gaps

def calculate_session_features(year, round_number):
    folder = Path("data/raw") / str(year) / str(round_number)       #putanja samo
    results = pd.read_csv(folder / "results.csv")

    features = results[["DriverId", "Abbreviation", "TeamName", "GridPosition"]].copy()
    features = features.rename(columns={"Abbreviation": "Driver", "TeamName": "Team"})

    features["GridPosition"] = features["GridPosition"].replace(0, 21)          #ako vozac nema startnu poziciju imamo 0 pa zamenjujemo sa 21

    sessions = {
        "FP1": "FP1GapPercent",
        "FP2": "FP2GapPercent",
        "FP3": "FP3GapPercent",
        "Q": "QualifyingGapPercent"
    }

    for session_name, column_name in sessions.items():
        path = folder / f"{session_name}_laps.csv"

        if path.exists():               #zbog sprinta
            try:
                laps = pd.read_csv(path)
                gaps = calculate_session_gap(laps)
                features[column_name] = features["Driver"].map(gaps)

            except pd.errors.EmptyDataError:
                features[column_name] = np.nan
                print(f"Prazan fajl: {path}")

        else:
            features[column_name] = np.nan

    pace = calculate_race_pace(year, round_number)

    features["RacePaceGap"] = features["Driver"].map(pace)
    return features

def calculate_stint_pace(laps):
    laps = clean_laps(laps)

    best_times = laps.groupby("Driver")["LapTimeSeconds"].transform("min")

    laps = laps[laps["LapTimeSeconds"] <= best_times * 1.10]

    stints = laps.groupby(["Driver", "Stint"])["LapTimeSeconds"].agg(["count", "median"])
    stints = stints[stints["count"] >= 5]

    driver_pace = stints.groupby("Driver")["median"].median()

    return driver_pace

def calculate_pace_gap(laps):
    driver_pace = calculate_stint_pace(laps)
    fastest_pace = driver_pace.min()
    gaps = (driver_pace - fastest_pace) / fastest_pace * 100

    return gaps

def calculate_race_pace(year, round_number):
    folder = Path("data/raw") / str(year) / str(round_number)
    all_gaps = []

    for session in ["FP1", "FP2", "FP3"]:
        path = folder / f"{session}_laps.csv"

        if path.exists():
            try:
                laps = pd.read_csv(path)
                gaps = calculate_pace_gap(laps)
                all_gaps.append(gaps)

            except pd.errors.EmptyDataError:
                continue

    if not all_gaps:
        return pd.Series(dtype=float)

    pace_table = pd.concat(all_gaps, axis=1)        #spajamo rezultate sva 3 treninga u jedan df

    return pace_table.median(axis=1)                #za jednog vozaca vracamo medianu rezultata sva tri treninga (HAM - x%...)

def calculate_dnf(status):

    #ako je dnf 1, ako je zavrsio 0
    if status in ["Finished", "Lapped"] or status.startswith("+"):
        return 0

    if status in ["Disqualified", "Did not start", "Withdrew"]:     #nije ni zavrsio a nije ni dnf
        return np.nan

    return 1

def load_history():
    all_results = []

    seasons = {
        2018: 21,
        2019: 21,
        2020: 17,
        2021: 22,
        2022: 22,
        2023: 22,
        2024: 24,
        2025: 24
    }

    for year, number_of_races in seasons.items():
        for round_number in range(1, number_of_races + 1):
            folder = Path("data/raw") / str(year) / str(round_number)
            results = pd.read_csv(folder / "results.csv")

            history = results[["DriverId", "Position", "Status"]].copy()

            history["Year"] = year
            history["Round"] = round_number

            history["Winner"] = (history["Position"] == 1).astype(int)
            history["DNF"] = history["Status"].apply(calculate_dnf)

            all_results.append(history)

    history = pd.concat(all_results, ignore_index=True)

    circuits = pd.read_csv("data/circuits.csv")

    history = history.merge(
        circuits,
        on=["Year", "Round"],
        how="left",
        validate="many_to_one"
    )

    return history

def get_previous_history(history, year, round_number):
    previous = history[
        (history["Year"] < year) |
        (
            (history["Year"] == year) &
            (history["Round"] < round_number)
        )
    ]

    return previous.sort_values(["Year", "Round"])

def calculate_avg_finish_last5(previous_history, driver_id):

    driver_history = previous_history[previous_history["DriverId"] == driver_id]
    last5 = driver_history.tail(5)

    return last5["Position"].mean()

def calculate_season_win_rate(previous_history, driver_id, year):

    #za tekucu sezonu
    season_history = previous_history[
        (previous_history["DriverId"] == driver_id) &
        (previous_history["Year"] == year)
    ]

    return season_history["Winner"].mean()

def calculate_dnf_rate(previous_history, driver_id):

    #za celu karijeru
    driver_history = previous_history[previous_history["DriverId"] == driver_id]

    return driver_history["DNF"].mean()

def calculate_track_avg_finish(previous_history, driver_id, circuit):

    #prosecna pozicija u karijeri na konkretnoj stazi
    track_history = previous_history[
        (previous_history["DriverId"] == driver_id) &
        (previous_history["Circuit"] == circuit)
    ]

    return track_history["Position"].mean()

def calculate_race_features(history, year, round_number):

    #pravimo df za konkretnu trku

    features = calculate_session_features(year, round_number)       #df koji pravimo
    previous = get_previous_history(history, year, round_number)    
    current = history[(history["Year"] == year) &(history["Round"] == round_number)]

    circuit = current["Circuit"].iloc[0]

    features["Year"] = year
    features["Round"] = round_number
    features["Circuit"] = circuit

    avg_finishes = []
    win_rates = []
    dnf_rates = []
    track_finishes = []

    for driver_id in features["DriverId"]:
        avg_finishes.append(calculate_avg_finish_last5(previous, driver_id))
        win_rates.append(calculate_season_win_rate(previous, driver_id, year))
        dnf_rates.append(calculate_dnf_rate(previous, driver_id))
        track_finishes.append(calculate_track_avg_finish(previous, driver_id, circuit))

    features["AvgFinishLast5"] = avg_finishes
    features["SeasonWinRate"] = win_rates
    features["DNFRate"] = dnf_rates
    features["TrackAvgFinish"] = track_finishes

    winners = current.set_index("DriverId")["Winner"]
    features["Winner"] = features["DriverId"].map(winners)          #ciljan promenljiva

    return features

def build_dataset():

    history = load_history()
    races = history[["Year", "Round"]].drop_duplicates()
    races = races.sort_values(["Year", "Round"])

    all_features = []

    for year, round_number in races.itertuples(index=False, name=None):
        features = calculate_race_features(history, year, round_number)
        all_features.append(features)

    dataset = pd.concat(all_features, ignore_index=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    dataset.to_csv("data/processed/dataset.csv", index=False)

if __name__ == "__main__":
    build_dataset()