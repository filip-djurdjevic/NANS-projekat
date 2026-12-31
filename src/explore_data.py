import tif1

year = 2024
round_number = 16

sessions = ["FP1", "FP2", "FP3", "Q", "R"]

for session_name in sessions:
    session = tif1.get_session(year, round_number, session_name)
    session.load()

    print(session_name, "Broj krugova:", len(session.laps))

    if session_name == "R":
        print(session.results[
            ["DriverId", "Abbreviation", "TeamName",
             "GridPosition", "Position", "Status"]
        ].to_string(index=False))