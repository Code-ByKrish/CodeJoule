# CodeJoule — Pre-Run Energy & Compute-Waste Profiler for Python / ML

**CodeJoule** is a lightweight, zero-dependency, offline-first CLI and HTML reporting tool that inspects Python, Pandas, and ML scripts **before execution** using Python's built-in `ast` module. It flags CPU- and memory-wasting anti-patterns, calculates a **0–100 Compute Waste Score**, suggests exact refactors, and estimates indicative **India-grid CO₂ and INR power-cost impact**.

> **How it differs from existing tools:** Runtime trackers like **CodeCarbon** and **Eco2AI** measure energy/CO₂ *during or after* a script runs. **CodeJoule shifts left**—catching inefficient loops, repeated I/O, and DataFrame copies *before* you burn laptop battery, cloud credits, or carbon.

---

## Detected Anti-Patterns (v0.1)

| Rule | Severity | Pattern Detected | Recommended Fix |
| :--- | :---: | :--- | :--- |
| `CJ001` | High / Med | `.iterrows()`, `.iteritems()`, `.itertuples()` | Vectorized Pandas/NumPy column operations |
| `CJ002` | High | `pd.concat()` / `df.append()` inside loops | Collect in a Python list, concat once after |
| `CJ003` | High | `read_csv()`, `open()`, etc. inside loops | Load/cache datasets once outside the loop |
| `CJ004` | Medium | Row-wise `.apply(..., axis=1)` | Vectorized math, `np.where()`, `np.select()` |
| `CJ005` | Medium | Nested loops (depth ≥ 2) | Set/dict lookup (`O(1)`), broadcasting, merges |
| `CJ006` | Low | String `+=` concatenation inside loops | List accumulation + `''.join()` |
| `CJ007` | Low | Redundant `.copy()` inside loops | Move `.copy()` outside the loop |

---

## Quick Start (Zero External Dependencies)

Requires **Python 3.10+**.

```bash
# 1. Scan a Python file and generate a standalone HTML report
python codejoule.py sample_pandas_wasteful.py --html codejoule_report.html

# 2. Scan an entire folder with JSON output (CI/CD friendly)
python codejoule.py ./src --json --fail-above 50

# 3. Run the live before/after runtime & memory benchmark
python codejoule.py demo_wasteful.py --benchmark demo_wasteful.py demo_optimized.py --html bench_report.html

# 4. Run automated tests
pytest -v
```

---

## Methodology & Transparency

- **Pre-run CO₂ and INR figures are heuristic estimates**, not hardware watt-meter readings.
- Default assumptions (configurable via CLI):
  - Active CPU/system draw: `35 W`
  - India grid carbon intensity: `0.716 kg CO₂/kWh`
  - Electricity tariff: `₹8.00 / kWh`
  - Monthly projection: `500 runs/month` (CI/student/team batch workload)
- For post-run hardware measurements, pair CodeJoule with **CodeCarbon** or **Eco2AI**.

---

## Author

**Krish Patel** · B.Tech CSE, ABES Engineering College, Ghaziabad
- GitHub: [github.com/Code-ByKrish](https://github.com/Code-ByKrish)
- LinkedIn: [linkedin.com/in/krishpatelofficial](https://www.linkedin.com/in/krishpatelofficial)
