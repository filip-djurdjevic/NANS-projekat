import tif1
from pathlib import Path


def collect_session(year, round_number, session_name):
    folder = Path("data/raw") / str(year) / str(round_number)
    folder.mkdir(parents=True, exist_ok=True)

    laps_path = folder / f"{session_name}_laps.csv"
    results_path = folder / "results.csv"

    # Provera da li su podaci vec preuzeti
    if laps_path.exists():
        if session_name != "R" or results_path.exists():
            print(f"Vec preuzeto: {year}, {round_number}, {session_name}")
            return

    # Preuzimanje sesije
    session = tif1.get_session(year, round_number, session_name)

    # Cuvanje podataka o krugovima
    session.laps.to_csv(laps_path, index=False)

    # Ako je sesija trka, cuvamo i konacne rezultate
    if session_name == "R":
        session.results.to_csv(results_path, index=False)

    print(f"Preuzeto: {year}, {round_number}, {session_name}")


def collect_race(year, round_number):
    sessions = ["FP1", "FP2", "FP3", "Q", "R"]

    for session_name in sessions:
        try:
            collect_session(year, round_number, session_name)

        except Exception as e:
            if "does not exist" in str(e):
                print(f"Sesija ne postoji: {year}, {round_number}, {session_name}")
            else:
                print(f"Greska: {year}, {round_number}, {session_name}")
                print(e)

def collect_season(year, number_of_races):
    for round_number in range(1, number_of_races + 1):
        print(f"\nPreuzimanje trke {round_number}/{number_of_races}, sezona {year}")

        collect_race(year, round_number)
def collect_all_seasons():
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
        print(f"\n===== SEZONA {year} =====")

        collect_season(year, number_of_races)
if __name__ == "__main__":
    collect_all_seasons()