import tif1
import pandas as pd
from pathlib import Path


def collect_circuits():
    all_circuits = []

    for year in range(2018, 2026):
        schedule = tif1.get_event_schedule(year)
        schedule = schedule[schedule["RoundNumber"] > 0]
        circuits = schedule[["RoundNumber", "CircuitId"]].copy()

        circuits = circuits.rename(columns={
            "RoundNumber": "Round",
            "CircuitId": "Circuit"
        })

        circuits["Year"] = year
        all_circuits.append(circuits)

    circuits = pd.concat(all_circuits, ignore_index=True)
    circuits = circuits[["Year", "Round", "Circuit"]]

    Path("data").mkdir(exist_ok=True)

    circuits.to_csv("data/circuits.csv", index=False)

if __name__ == "__main__":
    collect_circuits()