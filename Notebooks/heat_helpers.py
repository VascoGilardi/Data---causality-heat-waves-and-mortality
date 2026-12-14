"""Helper functions for the article "Too Hot to Survive?" (MGT-499, EPFL).

- load():        read a data file from the project's GitHub repository (or a local copy)
- fe_ols():      OLS with fixed effects (weighted demeaning), population weights, clustered standard errors
- reg_table():   regression table (coefficient, stars, standard error, model information)
- small_table(): compact one-line-per-model table
- draw_map():    map of France by département
- double_map():  interactive map by département and summer (temperature and death rate, with play button)
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

REPO = "https://raw.githubusercontent.com/VascoGilardi/Data---causality-heat-waves-and-mortality/main/data/"
LOCAL = "../data/"

# style used in all figures
INK, BLUE, GREY, RED, ORANGE, LIGHT = "#2a3f5f", "#23449B", "#94868F", "#C0392B", "#E08A3C", "#d6dcef"
SOURCE = "Source: INSEE death register, Météo-France reference stations; own calculations."
plt.rcParams.update({"font.family": "Verdana", "font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name, kind="csv", **kw):
    # GitHub first, then a local copy of the data folder
    for path in [REPO + name, LOCAL + name, "../" + name]:
        try:
            if kind == "csv":
                return pd.read_csv(path, dtype={"dep": str}, **kw)
            if path.startswith("http"):
                import urllib.request
                return json.loads(urllib.request.urlopen(path).read())
            return json.load(open(path))
        except Exception:
            continue
    raise FileNotFoundError(name)


def demean(X, groups, w, tol=1e-8, max_iter=500):
    # weighted alternating projections: subtract group means for each FE until convergence
    X = X.copy()
    for _ in range(max_iter):
        X_old = X.copy()
        for g in groups:
            sw = np.bincount(g, weights=w)
            for j in range(X.shape[1]):
                X[:, j] -= (np.bincount(g, weights=w * X[:, j]) / sw)[g]
        if np.abs(X - X_old).max() < tol:
            break
    return X


def fe_ols(df, y, xs, fe=(), weight="population", cluster=("dep",), cov="cluster"):
    # OLS with fixed effects (demeaning), weights and clustered standard errors
    d = df.dropna(subset=[y, weight] + xs).reset_index(drop=True)
    xs = [x for x in xs if d[x].std() > 0]                     # drop bins that never occur
    w = d[weight].to_numpy(float)
    M = d[[y] + xs].to_numpy(float)
    if fe:
        M = demean(M, [pd.factorize(d[g])[0] for g in fe], w)
        Y, X = M[:, 0], pd.DataFrame(M[:, 1:], columns=xs)
    else:
        Y, X = M[:, 0], sm.add_constant(pd.DataFrame(M[:, 1:], columns=xs))
    mod = sm.WLS(Y, X, weights=w)
    if cov == "cluster":
        g = np.column_stack([pd.factorize(d[c])[0] for c in cluster])
        res = mod.fit(cov_type="cluster", cov_kwds={"groups": g if g.shape[1] > 1 else g[:, 0]})
    elif cov == "robust":
        res = mod.fit(cov_type="HC1")
    else:
        res = mod.fit()
    res.info = dict(n=len(d), fe=list(fe), cluster="none" if cov != "cluster" else " & ".join(cluster),
                    controls=[x for x in xs if not x.startswith("T_")])
    return res


FE_NAMES = {"dep": "Département", "dep_month": "Département × month", "year": "Year", "year_month": "Year × month",
            "dep_year": "Département × year", "dow": "Day of week"}

def reg_table(results, keep, labels=None):
    # regression table: coefficient + stars, standard error in brackets, then model information
    rows, labels = {}, labels or {}
    for v in keep:
        c, s = [], []
        for r in results.values():
            if v in r.params.index:
                p = r.pvalues[v]
                star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
                c.append(f"{r.params[v]:.3f}{star}"); s.append(f"({r.bse[v]:.3f})")
            else:
                c.append(""); s.append("")
        rows[labels.get(v, v)] = c; rows[labels.get(v, v) + " "] = s
    for fe, name in FE_NAMES.items():
        if any(fe in r.info["fe"] for r in results.values()):
            rows[name + " FE"] = ["✓" if fe in r.info["fe"] else "" for r in results.values()]
    for lab, pre in [("Rain bins", "R_"), ("Wind bins", "W_"), ("Humidity bins", "H_")]:
        rows[lab] = ["✓" if any(c.startswith(pre) for c in r.info["controls"]) else "" for r in results.values()]
    rows["Pollution controls"] = [", ".join(p.upper() for p in ["no2", "pm10", "o3"] if p in r.info["controls"])
                                  for r in results.values()]
    rows["Clustered SE"] = [r.info["cluster"] for r in results.values()]
    rows["Observations"] = [f"{r.info['n']:,}" for r in results.values()]
    rows["R² (within)"] = [f"{r.rsquared:.3f}" for r in results.values()]
    return pd.DataFrame(rows, index=list(results.keys())).T

T_LABELS = {"T_lt15": "< 15 °C", "T_20_25": "20–25 °C", "T_25_28": "25–28 °C", "T_ge28": "≥ 28 °C"}


def small_table(results, vars_, labels):
    # compact table: coefficient with stars and standard error, one row per model
    out = {}
    for name, r in results.items():
        row = {}
        for v in vars_:
            p = r.pvalues[v]
            star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
            row[labels[v]] = f"{r.params[v]:.2f}{star} ({r.bse[v]:.2f})"
        out[name] = row
    return pd.DataFrame(out).T


def draw_map(ax, geo, values, cmap, title, unit):
    # colour each département by values[code]; Corsica (2A, 2B) = "20" as in the death data
    polys, vals = [], []
    for f in geo["features"]:
        code = "20" if f["properties"]["code"] in ("2A", "2B") else f["properties"]["code"]
        g = f["geometry"]
        for p in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            polys.append(np.array(p[0])); vals.append(values.get(code, np.nan))
    pc = PolyCollection(polys, array=np.array(vals), cmap=cmap, edgecolor="white", linewidth=0.3)
    ax.add_collection(pc); ax.autoscale_view(); ax.set_aspect(1.45); ax.axis("off")
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    cb = plt.colorbar(pc, ax=ax, shrink=0.6, pad=0.01); cb.set_label(unit, color=INK); cb.outline.set_visible(False)


def double_map(panel, geo, start=2003):
    # interactive map by département and summer (play button): temperature (left) and death rate (right) vs the département's own average
    import plotly.graph_objects as go
    from plotly.colors import sample_colorscale
    from plotly.subplots import make_subplots
    t = (panel.assign(temp=panel["tmean"] * panel["n_days"]).groupby(["dep", "year"])
         .agg(temp=("temp", "sum"), days=("n_days", "sum"), deaths=("deaths", "sum"), pop=("population", "first")))
    t["temp"], t["rate"] = t["temp"] / t["days"], t["deaths"] / t["pop"] * 1e5        # summer mean temperature, deaths per 100,000
    own = t.groupby("dep")[["temp", "rate"]].transform("mean")                       # the département's own 2000–2025 average
    t["d_temp"], t["d_rate"] = t["temp"] - own["temp"], (t["rate"] / own["rate"] - 1) * 100
    k = np.cos(np.radians(46.5))                                                     # keeps France's proportions
    shapes = []
    for f in geo["features"]:
        g, xs, ys = f["geometry"], [], []
        for p in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            xs += [round(c[0] * k, 3) for c in p[0]] + [None]; ys += [round(c[1], 3) for c in p[0]] + [None]
        code = f["properties"]["code"]
        shapes.append(("20" if code in ("2A", "2B") else code, "Corse" if code in ("2A", "2B") else f["properties"]["nom"], xs, ys))
    years = sorted(int(y) for y in panel["year"].unique())
    maps = [("d_temp", 2.5, 0.5, [[0, "#ffffff"], [0.4, "#f0b8a8"], [0.7, RED], [1, "#6b1610"]], " °C", 0.22),
            ("d_rate", 20, 5, [[0, "#ffffff"], [0.4, "#a9b8e0"], [0.7, BLUE], [1, "#101f4a"]], " %", 0.78)]

    def look(var, top, scale, year):                                                 # colours and hover texts of one summer
        out = []
        for code, name, _, _ in shapes:
            r = t.loc[(code, year)]
            out.append(dict(fillcolor=sample_colorscale(scale, [min(max(r[var] / top, 0), 1)])[0],
                            text=f"<b>{name}</b>, {year}<br>Mean temperature: {r.temp:.1f} °C ({r.d_temp:+.1f} vs usual)"
                                 f"<br>Deaths per 100,000: {r.rate:.0f} ({r.d_rate:+.1f} % vs usual)"))
        return out

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.04, subplot_titles=("Heat: summer temperature", "Mortality: summer death rate"))
    for j, (var, top, step, scale, unit, x) in enumerate(maps, 1):
        for (_, _, xs, ys), l in zip(shapes, look(var, top, scale, start)):
            fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", mode="lines", hoveron="fills", hoverinfo="text",
                                     line=dict(color="#b9b4b8", width=0.5), showlegend=False, **l), row=1, col=j)
    for j, (var, top, step, scale, unit, x) in enumerate(maps, 1):                   # colour bars below the maps
        ticks = np.arange(0, top + step / 2, step)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", hoverinfo="skip", showlegend=False,
                                 marker=dict(colorscale=scale, cmin=0, cmax=top, color=[0], showscale=True,
                                             colorbar=dict(orientation="h", x=x, xanchor="center", y=0.04, yanchor="top", len=0.36, thickness=10,
                                                           outlinecolor="#b9b4b8", outlinewidth=0.5, tickvals=ticks, tickfont=dict(size=10),
                                                           ticktext=["usual"] + [f"+{v:g}" for v in ticks[1:-1]] + [f"+{top:g}{unit}"]))), row=1, col=j)
        fig.update_xaxes(visible=False, row=1, col=j)
        fig.update_yaxes(visible=False, domain=[0.07, 1], scaleanchor="x" if j == 1 else "x2", row=1, col=j)
    fig.frames = [go.Frame(name=str(y), traces=list(range(2 * len(shapes))),
                           data=[go.Scatter(**l) for m in maps for l in look(m[0], m[1], m[3], y)]) for y in years]
    go_to = lambda ms: dict(mode="immediate", frame=dict(duration=ms, redraw=True), transition=dict(duration=0))
    fig.update_layout(height=600, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family="Verdana", color=INK, size=12),
                      sliders=[dict(active=years.index(start), x=0.26, len=0.72, pad=dict(t=50),
                                    currentvalue=dict(prefix="Summer ", font=dict(size=20)),
                                    steps=[dict(label=str(y), method="animate", args=[[str(y)], go_to(0)]) for y in years])],
                      updatemenus=[dict(type="buttons", direction="left", x=0, xanchor="left", y=0, yanchor="top", pad=dict(t=80),
                                        showactive=False,
                                        buttons=[dict(label="▶ Play", method="animate", args=[None, dict(go_to(900), fromcurrent=True)]),
                                                 dict(label="■ Pause", method="animate", args=[[None], go_to(0)])])])
    return fig
