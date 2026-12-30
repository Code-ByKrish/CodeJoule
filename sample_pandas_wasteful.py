"""Example Pandas/ML script containing common energy-waste anti-patterns for CodeJoule static scanning."""

import pandas as pd


def process_expenses(files):
    all_data = pd.DataFrame()

    for path in files:
        chunk = pd.read_csv(path)                       # CJ003: I/O inside loop
        working = chunk.copy()                          # CJ007: redundant .copy() in loop
        all_data = pd.concat([all_data, working])       # CJ002: repeated concat in loop

    total = 0.0
    for idx, row in all_data.iterrows():                # CJ001: slow row-wise iterrows()
        total += row["amount"]

    all_data["taxed"] = all_data.apply(                 # CJ004: row-wise apply(axis=1)
        lambda r: r["amount"] * 1.18, axis=1
    )

    log = ""
    for item in all_data["category"]:
        log += f"{item},"                               # CJ006: string += in loop

    return total, log
