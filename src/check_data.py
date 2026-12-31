from pathlib import Path
import pandas as pd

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

total_races = 0
total_drivers = 0

missing_sessions = {
    "FP1": 0,
    "FP2": 0,
    "FP3": 0,
    "Q": 0,
    "R": 0
}

for year, number_of_races in seasons.items():
    season_races = 0
    season_drivers = 0

    for round_number in range(1, number_of_races + 1):
        folder = Path("data/raw") / str(year) / str(round_number)

        for session in missing_sessions:
            path = folder / f"{session}_laps.csv"

            if not path.exists():
                missing_sessions[session] += 1

        results_path = folder / "results.csv"

        if not results_path.exists():
            print(f"Nedostaju rezultati: {year}, {round_number}")
            continue

        results = pd.read_csv(results_path)

        if results.empty:
            print(f"Prazni rezultati: {year}, {round_number}")
            continue

        winners = (results["Position"] == 1).sum()

        if winners != 1:
            print(f"Nevalidan broj pobednika: {year}, {round_number}")
            continue

        if results["DriverId"].isna().any() or results["DriverId"].duplicated().any():
            print(f"Nevalidni ID vozaca: {year}, {round_number}")
            continue

        season_races += 1
        season_drivers += len(results)

    total_races += season_races
    total_drivers += season_drivers

    print(f"{year}: {season_races} trka, {season_drivers} zapisa")

print("\n===== UKUPNO =====")
print("Broj validnih trka:", total_races)
print("Broj zapisa o vozacima:", total_drivers)

print("\n===== NEDOSTAJUCE SESIJE =====")

for session, count in missing_sessions.items():
    print(f"{session}: {count}")