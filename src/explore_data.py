import fastf1
from pathlib import Path

Path("cache").mkdir(exist_ok=True)

fastf1.Cache.configure(cache_dir="cache")

schedule = fastf1.get_event_schedule(2024, include_testing=False)

print(schedule[["RoundNumber", "EventName", "EventFormat"]])