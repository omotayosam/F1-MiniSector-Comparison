"""
F1 Minisector Comparison Model
================================
Compares two drivers across minisectors and visualizes:
  - Fastest driver per minisector (color-coded on track map)
  - Delta time between drivers
  - Speed trap values per minisector
  - Throttle / Brake overlay

Usage:
    python minisector_compare.py
        --year 2023
        --gp "Bahrain"
        --session "Q" 
        --driver1 VER 
        --driver2 LEC 
        --minisectors 25
        --output comparison.html
"""

import argparse
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import fastf1
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

# -------------------------------------------------
# DRIVER COLOURS  (fallback if not found in FastF1)
# ------------------------------------------------
DRIVER_COLORS = {
    "VER": "#3671C6", "PER": "#3671C6",
    "LEC": "#E8002D", "SAI": "#E8002D",
    "HAM": "#27F4D2", "RUS": "#27F4D2",
    "NOR": "#FF8000", "PIA": "#FF8000",
    "ALO": "#358C75", "STR": "#358C75",
    "ALB": "#64C4FF", "SAR": "#64C4FF",
    "GAS": "#2293D1", "OCO": "#2293D1",
    "HUL": "#B6BABD", "MAG": "#B6BABD",
    "TSU": "#6692FF", "RIC": "#6692FF",
    "BOT": "#C92D4B", "ZHO": "#C92D4B",
    "DEV": "#2B4562",
}

MINISECTOR_COLORS = {
    "tie": "#FFFFFF",
    "unknown": "#444444",
}


def get_driver_color(driver: str, session) -> str:
    try:
        return "#" + session.results.loc[
            session.results["Abbreviation"] == driver, "TeamColor"
        ].values[0]
    except Exception:
        return DRIVER_COLORS.get(driver, "#AAAAAA")


# -------------------------------
# DATA LOADING
# -------------------------------

def load_session(year: int, gp: str, identifier: str) -> fastf1.core.Session:
    print(f"[FastF1] Loading {year} {gp} – {identifier} …")
    fastf1.Cache.enable_cache("./ff1_cache")
    session = fastf1.get_session(year, gp, identifier)
    session.load(telemetry=True, weather=False, messages=False)
    print(f"[FastF1] Session loaded: {session.event['EventName']} @ "
          f"{session.event['Location']} ({session.event['Country']})")
    return session


def get_fastest_lap(session, driver: str):
    laps = session.laps.pick_driver(driver)
    lap = laps.pick_fastest()
    if lap is None or lap.empty:
        raise ValueError(f"No fast lap found for {driver}")
    return lap


# -------------------------------
# TELEMETRY PROCESSING
# -------------------------------

def get_enriched_telemetry(lap) -> pd.DataFrame:
    """Return car telemetry merged with XY position on a common Distance index."""
    car  = lap.get_car_data(interpolate_edges=True).add_distance()
    pos  = lap.get_pos_data(interpolate_edges=True)

    # Merge on time index then forward-fill
    tel = car.merge_channels(pos)
    tel = tel.dropna(subset=["X", "Y", "Speed"]).reset_index(drop=True)
    return tel


def assign_minisectors(tel: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """Add a 'Minisector' column (1-based) based on equal distance splits."""
    d_min = tel["Distance"].min()
    d_max = tel["Distance"].max()
    boundaries = np.linspace(d_min, d_max, n + 1)
    tel = tel.copy()
    tel["Minisector"] = pd.cut(
        tel["Distance"],
        bins=boundaries,
        labels=range(1, n + 1),
        include_lowest=True,
    ).astype(int)
    return tel


# -------------------------------
# MINISECTOR COMPARISON
# -------------------------------

def compute_minisector_stats(tel: pd.DataFrame, n_minisectors: int) -> pd.DataFrame:
    """
    For each minisector return:
        - avg_speed, max_speed
        - avg_throttle, avg_brake
        - entry_time, exit_time  (seconds from lap start)
        - duration
        - mean_x, mean_y  (track position)
        - start_x, start_y, end_x, end_y
    """
    tel = assign_minisectors(tel, n_minisectors)

    rows = []
    for ms, grp in tel.groupby("Minisector"):
        grp = grp.sort_values("Distance")
        rows.append({
            "Minisector":   ms,
            "avg_speed":    grp["Speed"].mean(),
            "max_speed":    grp["Speed"].max(),
            "avg_throttle": grp["Throttle"].mean() if "Throttle" in grp else np.nan,
            "avg_brake":    grp["Brake"].astype(float).mean() if "Brake" in grp else np.nan,
            "entry_time":   grp["SessionTime"].iloc[0].total_seconds(),
            "exit_time":    grp["SessionTime"].iloc[-1].total_seconds(),
            "mean_x":       grp["X"].mean(),
            "mean_y":       grp["Y"].mean(),
            "start_x":      grp["X"].iloc[0],
            "start_y":      grp["Y"].iloc[0],
            "end_x":        grp["X"].iloc[-1],
            "end_y":        grp["Y"].iloc[-1],
            "x_coords":     grp["X"].tolist(),
            "y_coords":     grp["Y"].tolist(),
        })
    return pd.DataFrame(rows).set_index("Minisector")


def compare_minisectors(stats1: pd.DataFrame, stats2: pd.DataFrame,
                        lap1_time: float, lap2_time: float) -> pd.DataFrame:
    """Merge stats and determine fastest driver per minisector + deltas."""
    df = stats1.add_suffix("_d1").join(stats2.add_suffix("_d2"), how="inner")

    # Duration-based comparison
    df["duration_d1"] = df["exit_time_d1"] - df["entry_time_d1"]
    df["duration_d2"] = df["exit_time_d2"] - df["entry_time_d2"]
    df["fastest"]     = np.where(
        df["duration_d1"] < df["duration_d2"], "d1",
        np.where(df["duration_d1"] > df["duration_d2"], "d2", "tie")
    )
    df["delta"]       = df["duration_d2"] - df["duration_d1"]   # + means d1 faster
    df["cumulative_delta"] = df["delta"].cumsum()

    # Speed delta
    df["speed_delta"] = df["avg_speed_d1"] - df["avg_speed_d2"]

    return df


# -------------------------------
# VISUALISATION
# -------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>F1 Minisector Comparison — {d1} vs {d2}</title>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg:       #0a0a0f;
    --surface:  #111118;
    --border:   #1e1e2e;
    --text:     #e2e2f0;
    --muted:    #6b6b8a;
    --d1:       {c1};
    --d2:       {c2};
    --accent:   #f5c518;
  }}
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: 'Rajdhani', sans-serif;
    font-size: 15px;
    line-height: 1.5;
    min-height: 100vh;
  }}

  /* -- HEADER -- */
  header {{
    padding: 28px 40px 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 28px;
    background: linear-gradient(180deg, #0d0d16 0%, var(--bg) 100%);
  }}
  .logo-stripe {{
    width: 6px;
    height: 52px;
    background: linear-gradient(180deg, var(--d1) 50%, var(--d2) 50%);
    border-radius: 3px;
    flex-shrink: 0;
  }}
  header h1 {{
    font-family: 'Orbitron', monospace;
    font-weight: 900;
    font-size: 1.55rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    line-height: 1.15;
  }}
  header h1 span.d1 {{ color: var(--d1); }}
  header h1 span.d2 {{ color: var(--d2); }}
  .meta {{
    margin-left: auto;
    text-align: right;
    font-size: 0.78rem;
    color: var(--muted);
    font-family: 'Orbitron', monospace;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    line-height: 1.8;
  }}
  .meta strong {{ color: var(--accent); font-weight: 600; }}

  /* -- LAP TIMES BAR -- */
  .laptimes {{
    display: flex;
    gap: 0;
    border-bottom: 1px solid var(--border);
    background: var(--surface);
  }}
  .laptime-card {{
    flex: 1;
    padding: 14px 40px;
    display: flex;
    align-items: center;
    gap: 16px;
  }}
  .laptime-card + .laptime-card {{
    border-left: 1px solid var(--border);
  }}
  .driver-pill {{
    font-family: 'Orbitron', monospace;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.1em;
    padding: 4px 12px;
    border-radius: 4px;
    background: color-mix(in srgb, var(--col) 18%, transparent);
    color: var(--col);
    border: 1px solid color-mix(in srgb, var(--col) 40%, transparent);
  }}
  .time-val {{
    font-family: 'Orbitron', monospace;
    font-size: 1.4rem;
    font-weight: 700;
    letter-spacing: 0.04em;
  }}
  .time-delta {{
    font-size: 0.82rem;
    color: var(--muted);
    font-family: 'Orbitron', monospace;
  }}
  .time-delta.faster {{ color: #4ade80; }}
  .time-delta.slower {{ color: #f87171; }}

  /* -- LEGEND -- */
  .legend {{
    display: flex;
    gap: 24px;
    padding: 12px 40px;
    border-bottom: 1px solid var(--border);
    font-size: 0.78rem;
    font-family: 'Orbitron', monospace;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
    background: var(--surface);
    flex-wrap: wrap;
  }}
  .legend-item {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .legend-dot {{
    width: 12px; height: 12px;
    border-radius: 50%;
    flex-shrink: 0;
  }}

  /* -- MAIN GRID -- */
  .main-grid {{
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    grid-template-rows: auto auto;
    gap: 1px;
    background: var(--border);
    flex: 1;
  }}
  .panel {{
    background: var(--bg);
    padding: 24px 32px;
  }}
  .panel-title {{
    font-family: 'Orbitron', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .panel-title::after {{
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }}
  .panel.track-panel {{
    grid-row: 1 / 3;
  }}

  /* -- PLOTLY CONTAINERS -- */
  .plot-wrap {{
    width: 100%;
    min-height: 380px;
  }}
  .plot-wrap.tall {{
    min-height: 520px;
  }}
  .plot-wrap.short {{
    min-height: 260px;
  }}

  /* -- FOOTER -- */
  footer {{
    padding: 14px 40px;
    border-top: 1px solid var(--border);
    font-size: 0.72rem;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    font-family: 'Orbitron', monospace;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    background: var(--surface);
  }}
</style>
</head>
<body>

<header>
  <div class="logo-stripe"></div>
  <div>
    <h1><span class="d1">{d1}</span> <span style="color:var(--muted);font-weight:400">vs</span> <span class="d2">{d2}</span></h1>
    <div style="font-size:0.78rem;color:var(--muted);margin-top:4px;font-family:'Rajdhani',sans-serif;letter-spacing:0.04em;">
      Minisector Comparison  ·  {n_ms} sectors
    </div>
  </div>
  <div class="meta">
    <div>{event_name}</div>
    <div>{location} · {country}</div>
    <div><strong>{session_type}</strong> · {year}</div>
  </div>
</header>

<div class="laptimes">
  <div class="laptime-card">
    <div class="driver-pill" style="--col:{c1}">{d1}</div>
    <div class="time-val">{t1}</div>
    <div class="time-delta {faster1}">{gap1}</div>
  </div>
  <div class="laptime-card">
    <div class="driver-pill" style="--col:{c2}">{d2}</div>
    <div class="time-val">{t2}</div>
    <div class="time-delta {faster2}">{gap2}</div>
  </div>
</div>

<div class="legend">
  <div class="legend-item"><div class="legend-dot" style="background:{c1}"></div>{d1} faster</div>
  <div class="legend-item"><div class="legend-dot" style="background:{c2}"></div>{d2} faster</div>
  <div class="legend-item"><div class="legend-dot" style="background:#ffffff"></div>Tie / &lt;5ms</div>
</div>

<div class="main-grid">
  <div class="panel track-panel">
    <div class="panel-title">Track Map · Fastest Driver per Minisector</div>
    <div class="plot-wrap tall" id="track-plot"></div>
  </div>
  <div class="panel">
    <div class="panel-title">Cumulative Delta Time (s)</div>
    <div class="plot-wrap short" id="delta-plot"></div>
  </div>
  <div class="panel">
    <div class="panel-title">Speed · Throttle · Brake per Minisector</div>
    <div class="plot-wrap" id="telemetry-plot"></div>
  </div>
</div>

<footer>
  <span>Data via FastF1</span>
  <span>Minisector model · {d1} vs {d2}</span>
</footer>

<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<script>
const LAYOUT_BASE = {{
  paper_bgcolor: 'transparent',
  plot_bgcolor:  'transparent',
  font: {{ family: "'Rajdhani', sans-serif", color: '#e2e2f0', size: 12 }},
  margin: {{ t: 10, b: 40, l: 50, r: 20 }},
  xaxis: {{ gridcolor: '#1e1e2e', zerolinecolor: '#1e1e2e', tickfont: {{ size: 10 }} }},
  yaxis: {{ gridcolor: '#1e1e2e', zerolinecolor: '#1e1e2e', tickfont: {{ size: 10 }} }},
  legend: {{ bgcolor: 'rgba(17,17,24,0.8)', bordercolor: '#1e1e2e', borderwidth: 1 }},
  hovermode: 'x unified',
  hoverlabel: {{ bgcolor: '#111118', bordercolor: '#1e1e2e', font: {{ family: "'Rajdhani', sans-serif", color: "ffffff" }} }},
}};

/* -- TRACK PLOT -- */
{track_plot_js}

/* -- DELTA PLOT -- */
{delta_plot_js}

/* -- TELEMETRY PLOT -- */
{telemetry_plot_js}

/* Responsive resize */
window.addEventListener('resize', () => {{
  Plotly.Plots.resize('track-plot');
  Plotly.Plots.resize('delta-plot');
  Plotly.Plots.resize('telemetry-plot');
}});
</script>
</body>
</html>
"""


def format_laptime(seconds: float) -> str:
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:06.3f}"


def build_track_plot_js(tel1, tel2, cmp: pd.DataFrame,
                        d1: str, d2: str, c1: str, c2: str, n_ms: int) -> str:
    """Build Plotly JS for the track map."""
    traces = []

    # Background track (grey)
    traces.append({
        "type": "scatter",
        "x": tel1["X"].tolist(),
        "y": tel1["Y"].tolist(),
        "mode": "lines",
        "line": {"color": "#1e1e2e", "width": 14},
        "hoverinfo": "skip",
        "showlegend": False,
        "name": "track_bg",
    })

    # Coloured minisector segments
    for ms in cmp.index:
        row = cmp.loc[ms]
        fastest = row["fastest"]
        if fastest == "d1":
            color = c1
        elif fastest == "d2":
            color = c2
        else:
            color = "#ffffff"

        xs = row["x_coords_d1"]
        ys = row["y_coords_d1"]
        delta_ms = row["delta"] * 1000
        speed1 = row["avg_speed_d1"]
        speed2 = row["avg_speed_d2"]
        throttle1 = row.get("avg_throttle_d1", float("nan"))
        throttle2 = row.get("avg_throttle_d2", float("nan"))

        hover = (
            f"<b>Minisector {ms}</b><br>"
            f"Fastest: <b>{d1 if fastest == 'd1' else d2 if fastest == 'd2' else 'TIE'}</b><br>"
            f"Δ {delta_ms:+.1f} ms<br>"
            f"Speed {d1}: {speed1:.1f} km/h<br>"
            f"Speed {d2}: {speed2:.1f} km/h<br>"
            f"Throttle {d1}: {throttle1:.0f}%<br>"
            f"Throttle {d2}: {throttle2:.0f}%"
        )

        traces.append({
            "type": "scatter",
            "x": xs,
            "y": ys,
            "mode": "lines",
            "line": {"color": color, "width": 5},
            "hovertemplate": hover + "<extra></extra>",
            "showlegend": False,
            "name": f"ms_{ms}",
        })

    # Start/finish marker
    sx, sy = tel1["X"].iloc[0], tel1["Y"].iloc[0]
    traces.append({
        "type": "scatter",
        "x": [sx], "y": [sy],
        "mode": "markers+text",
        "marker": {"symbol": "diamond", "size": 14, "color": "#f5c518",
                   "line": {"color": "#000", "width": 1}},
        "text": ["S/F"],
        "textposition": "top center",
        "textfont": {"family": "Orbitron, monospace", "size": 9, "color": "#f5c518"},
        "hoverinfo": "skip",
        "showlegend": False,
        "name": "sf",
    })

    layout = {
        "paper_bgcolor": "transparent",
        "plot_bgcolor":  "transparent",
        "font": {"family": "'Rajdhani', sans-serif", "color": "#e2e2f0"},
        "margin": {"t": 10, "b": 10, "l": 10, "r": 10},
        "xaxis": {"visible": False, "scaleanchor": "y", "scaleratio": 1},
        "yaxis": {"visible": False},
        "hovermode": "closest",
        "hoverlabel": {"bgcolor": "#111118", "bordercolor": "#1e1e2e",
                       "font": {"family": "'Rajdhani', sans-serif", "color": "ffffff"}},
    }

    import json
    return (
        f"Plotly.newPlot('track-plot', {json.dumps(traces)}, "
        f"{json.dumps(layout)}, {{responsive: true, displayModeBar: false}});"
    )


def build_delta_plot_js(cmp: pd.DataFrame, d1: str, d2: str,
                        c1: str, c2: str) -> str:
    import json

    ms_nums = cmp.index.tolist()
    cum_delta = cmp["cumulative_delta"].tolist()
    colors = [c1 if v > 0 else c2 if v < 0 else "#ffffff" for v in cum_delta]

    traces = [
        {
            "type": "bar",
            "x": ms_nums,
            "y": cum_delta,
            "marker": {"color": colors, "opacity": 0.85},
            "name": f"Cumulative Δ (s)",
            "hovertemplate": "MS %{x}<br>Δ %{y:.3f} s<extra></extra>",
        },
        {
            "type": "scatter",
            "x": ms_nums,
            "y": cum_delta,
            "mode": "lines",
            "line": {"color": "#f5c518", "width": 1.5, "dash": "dot"},
            "showlegend": False,
            "hoverinfo": "skip",
        },
    ]

    layout = {
        **{
            "paper_bgcolor": "transparent",
            "plot_bgcolor":  "transparent",
            "font": {"family": "'Rajdhani', sans-serif", "color": "#e2e2f0", "size": 11},
            "margin": {"t": 10, "b": 36, "l": 54, "r": 14},
            "xaxis": {"gridcolor": "#1e1e2e", "title": "Minisector", "tickfont": {"size": 10}},
            "yaxis": {"gridcolor": "#1e1e2e", "zerolinecolor": "#555",
                      "title": f"Δ (s) — +ve = {d1} ahead",
                      "tickfont": {"size": 10}},
            "hovermode": "x unified",
            "hoverlabel": {"bgcolor": "#111118", "bordercolor": "#1e1e2e",
                           "font": {"family": "'Rajdhani', sans-serif", "color": "ffffff"}},
            "shapes": [{"type": "line", "x0": 0, "x1": 1, "xref": "paper",
                        "y0": 0, "y1": 0, "yref": "y",
                        "line": {"color": "#ffffff", "width": 1, "dash": "dash"}}],
            "annotations": [
                {"x": 0.02, "y": 0.96, "xref": "paper", "yref": "paper",
                 "text": f"<b style='color:{c1}'>{d1}</b> ahead →",
                 "font": {"size": 10, "color": c1, "family": "Orbitron, monospace"},
                 "showarrow": False, "align": "left"},
                {"x": 0.02, "y": 0.06, "xref": "paper", "yref": "paper",
                 "text": f"← <b style='color:{c2}'>{d2}</b> ahead",
                 "font": {"size": 10, "color": c2, "family": "Orbitron, monospace"},
                 "showarrow": False, "align": "left"},
            ],
        }
    }

    return (
        f"Plotly.newPlot('delta-plot', {json.dumps(traces)}, "
        f"{json.dumps(layout)}, {{responsive: true, displayModeBar: false}});"
    )


def build_telemetry_plot_js(cmp: pd.DataFrame, d1: str, d2: str,
                             c1: str, c2: str) -> str:
    import json

    ms_nums = cmp.index.tolist()
    speed1 = cmp["avg_speed_d1"].tolist()
    speed2 = cmp["avg_speed_d2"].tolist()
    thr1   = cmp["avg_throttle_d1"].tolist()
    thr2   = cmp["avg_throttle_d2"].tolist()
    brk1   = (cmp["avg_brake_d1"] * 100).tolist()
    brk2   = (cmp["avg_brake_d2"] * 100).tolist()

    traces = [
        # Speed
        {"type": "scatter", "x": ms_nums, "y": speed1, "mode": "lines",
         "line": {"color": c1, "width": 2}, "name": f"{d1} Speed",
         "yaxis": "y", "hovertemplate": f"{d1} %{{y:.0f}} km/h<extra></extra>"},
        {"type": "scatter", "x": ms_nums, "y": speed2, "mode": "lines",
         "line": {"color": c2, "width": 2, "dash": "dash"}, "name": f"{d2} Speed",
         "yaxis": "y", "hovertemplate": f"{d2} %{{y:.0f}} km/h<extra></extra>"},
        # Throttle
        {"type": "scatter", "x": ms_nums, "y": thr1, "mode": "lines",
         "line": {"color": c1, "width": 1.5, "dash": "dot"}, "name": f"{d1} Throttle",
         "yaxis": "y2", "hovertemplate": f"{d1} throttle %{{y:.0f}}%<extra></extra>"},
        {"type": "scatter", "x": ms_nums, "y": thr2, "mode": "lines",
         "line": {"color": c2, "width": 1.5, "dash": "dot"}, "name": f"{d2} Throttle",
         "yaxis": "y2", "hovertemplate": f"{d2} throttle %{{y:.0f}}%<extra></extra>"},
        # Brake
        {"type": "bar", "x": ms_nums, "y": brk1,
         "marker": {"color": c1, "opacity": 0.3}, "name": f"{d1} Brake",
         "yaxis": "y2", "hovertemplate": f"{d1} brake %{{y:.0f}}%<extra></extra>"},
        {"type": "bar", "x": ms_nums, "y": brk2,
         "marker": {"color": c2, "opacity": 0.3}, "name": f"{d2} Brake",
         "yaxis": "y2", "hovertemplate": f"{d2} brake %{{y:.0f}}%<extra></extra>"},
    ]

    layout = {
        "paper_bgcolor": "transparent",
        "plot_bgcolor":  "transparent",
        "font": {"family": "'Rajdhani', sans-serif", "color": "#e2e2f0", "size": 11},
        "margin": {"t": 10, "b": 36, "l": 54, "r": 54},
        "xaxis": {"gridcolor": "#1e1e2e", "title": "Minisector", "tickfont": {"size": 10}},
        "yaxis": {
            "gridcolor": "#1e1e2e", "title": "Speed (km/h)",
            "tickfont": {"size": 10}, "side": "left",
        },
        "yaxis2": {
            "gridcolor": "rgba(0,0,0,0)", "title": "Throttle / Brake (%)",
            "tickfont": {"size": 10}, "overlaying": "y",
            "side": "right", "range": [0, 130],
        },
        "barmode": "overlay",
        "hovermode": "x unified",
        "legend": {"bgcolor": "rgba(17,17,24,0.8)", "bordercolor": "#1e1e2e",
                   "borderwidth": 1, "font": {"size": 10}},
        "hoverlabel": {"bgcolor": "#111118", "bordercolor": "#1e1e2e",
                       "font": {"family": "'Rajdhani', sans-serif", "color": "ffffff"}},
    }

    return (
        f"Plotly.newPlot('telemetry-plot', {json.dumps(traces)}, "
        f"{json.dumps(layout)}, {{responsive: true, displayModeBar: false}});"
    )


# -------------------------------
# MAIN
# -------------------------------

def main():
    parser = argparse.ArgumentParser(description="F1 Minisector Comparison")
    parser.add_argument("--year",        type=int,   required=True,  help="Season year (e.g. 2023)")
    parser.add_argument("--gp",          type=str,   required=True,  help="Grand Prix name or round number")
    parser.add_argument("--session",     type=str,   default="Q",    help="Session type: Q, R, FP1, FP2, FP3, S")
    parser.add_argument("--driver1",     type=str,   required=True,  help="Driver 1 abbreviation (e.g. VER)")
    parser.add_argument("--driver2",     type=str,   required=True,  help="Driver 2 abbreviation (e.g. LEC)")
    parser.add_argument("--minisectors", type=int,   default=25,     help="Number of minisectors (default: 25)")
    parser.add_argument("--output",      type=str,   default="comparison.html", help="Output HTML file")
    args = parser.parse_args()

    d1, d2 = args.driver1.upper(), args.driver2.upper()

    # 1. Load session
    session = load_session(args.year, args.gp, args.session)

    c1 = get_driver_color(d1, session)
    c2 = get_driver_color(d2, session)
    print(f"[Colours] {d1} → {c1}   {d2} → {c2}")

    # 2. Get fastest laps
    print(f"[Laps] Fetching fastest laps for {d1} and {d2} …")
    lap1 = get_fastest_lap(session, d1)
    lap2 = get_fastest_lap(session, d2)

    t1 = lap1["LapTime"].total_seconds()
    t2 = lap2["LapTime"].total_seconds()
    print(f"[Laps] {d1}: {format_laptime(t1)}   {d2}: {format_laptime(t2)}")

    # 3. Telemetry
    print("[Telemetry] Extracting …")
    tel1 = get_enriched_telemetry(lap1)
    tel2 = get_enriched_telemetry(lap2)

    # 4. Minisector stats
    print(f"[Minisectors] Computing {args.minisectors} minisectors …")
    stats1 = compute_minisector_stats(tel1, args.minisectors)
    stats2 = compute_minisector_stats(tel2, args.minisectors)

    # 5. Comparison
    cmp = compare_minisectors(stats1, stats2, t1, t2)
    d1_wins = (cmp["fastest"] == "d1").sum()
    d2_wins = (cmp["fastest"] == "d2").sum()
    ties    = (cmp["fastest"] == "tie").sum()
    print(f"[Result] {d1}: {d1_wins} sectors  |  {d2}: {d2_wins} sectors  |  Ties: {ties}")

    # 6. Build HTML
    gap = abs(t1 - t2)
    faster_driver = d1 if t1 < t2 else d2
    gap_str = f"+{gap:.3f}s"

    faster1 = "faster" if t1 < t2 else ("slower" if t1 > t2 else "")
    faster2 = "faster" if t2 < t1 else ("slower" if t2 > t1 else "")
    gap1 = "POLE" if t1 < t2 else f"+{gap:.3f}s" if t1 > t2 else "="
    gap2 = "POLE" if t2 < t1 else f"+{gap:.3f}s" if t2 > t1 else "="

    track_js     = build_track_plot_js(tel1, tel2, cmp, d1, d2, c1, c2, args.minisectors)
    delta_js     = build_delta_plot_js(cmp, d1, d2, c1, c2)
    telemetry_js = build_telemetry_plot_js(cmp, d1, d2, c1, c2)

    html = HTML_TEMPLATE.format(
        d1=d1, d2=d2, c1=c1, c2=c2,
        n_ms=args.minisectors,
        event_name=session.event["EventName"],
        location=session.event["Location"],
        country=session.event["Country"],
        session_type=args.session,
        year=args.year,
        t1=format_laptime(t1), t2=format_laptime(t2),
        faster1=faster1, faster2=faster2,
        gap1=gap1, gap2=gap2,
        track_plot_js=track_js,
        delta_plot_js=delta_js,
        telemetry_plot_js=telemetry_js,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n  Saved -> {args.output}")
    print(f"   Open in any browser. No server needed.")


if __name__ == "__main__":
    main()
