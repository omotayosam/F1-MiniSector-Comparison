# F1 Minisector Comparison Model

Compares two drivers across minisectors and renders an **interactive HTML dashboard** showing:

| Panel       | What it shows                               |
| ----------- | ------------------------------------------- |
| Track map   | Every minisector coloured by fastest driver |
| Delta chart | Cumulative time gap across the lap          |
| Telemetry   | Speed · Throttle % · Brake % per minisector |

---

## Installation

```bash
pip install fastf1 plotly numpy pandas
```

---

## Quick start (real data)

```bash
python minisector_compare.py --year 2025 --gp "Bahrain" --session Q --driver1 VER --driver2 LEC --minisectors 25 --output ver_vs_lec.html
```

Open the html file in any browser — no server needed.

---

## All arguments

| Flag            | Default           | Description                                                     |
| --------------- | ----------------- | --------------------------------------------------------------- |
| `--year`        | required          | Season (e.g. `2023`)                                            |
| `--gp`          | required          | Race name (`"Bahrain"`) or round number (`1`)                   |
| `--session`     | `Q`               | `Q` qualifying · `R` race · `FP1/FP2/FP3` practice · `S` sprint |
| `--driver1`     | required          | Three-letter code e.g. `VER`                                    |
| `--driver2`     | required          | Three-letter code e.g. `HAM`                                    |
| `--minisectors` | `25`              | How many equal-distance slices to cut the lap into              |
| `--output`      | `comparison.html` | Output filename                                                 |

---

## How minisectors work

1. Fastest lap for each driver is loaded from FastF1.
2. Telemetry (Speed, Throttle, Brake) is merged with XY position data.
3. The lap distance is split into **N equal segments** (minisectors).
4. For each minisector the model computes how long each driver spent traversing it.
5. The faster driver wins the minisector → segment coloured in their team colour.
6. Delta time is accumulated across the lap to show where time is won/lost.

---

## Colour coding

- **Team colours** are fetched live from FastF1 session results.
- Segments where both drivers are within **5 ms** are shown in **white** (tie).
