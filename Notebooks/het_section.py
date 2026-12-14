"""Calculations for the heterogeneity section (Section 6) of the report.

Same data, baseline and design for Z as Analysis_v4.ipynb (sections 0 and 6).
Importing this file runs everything (about 2 minutes) and exposes the results,
tables and figure functions used in Report_Heterogeneity.ipynb.
"""
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib import font_manager

warnings.filterwarnings("ignore")
DATA, FIG = "../data", "Figures"
os.makedirs(FIG, exist_ok=True)
KW = dict(sep=";", decimal=",", dtype={"dep": str}, encoding="utf-8-sig")
SUMMER, EXCLUDE_YEARS = [6, 7, 8, 9], [2003]
IDF = ["75", "77", "78", "91", "92", "93", "94", "95"]

INK, BLUE, GREY, RED, ORANGE = "#2a3f5f", "#23449B", "#94868F", "#C0392B", "#E08A3C"
FONT = "Verdana" if any("Verdana" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- daily data, bins, monthly panel (Analysis_v4, 0.2–0.7)
deaths = pd.read_csv(f"{DATA}/DECES_2000_2025.csv", parse_dates=["date"], **KW)
temp = pd.read_csv(f"{DATA}/TEMPERATURE_REF_2000_2025.csv", parse_dates=["date"], **KW)
pop = pd.read_csv(f"{DATA}/POPULATION_DEP_2000_2025.csv", **KW)
WIND_FILE = next(f for f in [f"{DATA}/WIND_REF_2000_2025.csv", f"{DATA}/OneDrive_1_11/WIND_REF_2000_2025.csv"] if os.path.exists(f))
wind = (pd.read_csv(WIND_FILE, parse_dates=["date"], **KW)[["date", "dep", "wind_mean"]]
        .rename(columns={"wind_mean": "wind"}).sort_values(["dep", "date"]))
wind["wind"] = wind.groupby("dep")["wind"].transform(lambda x: x.interpolate(limit=3))
hum = (pd.read_csv(f"{DATA}/HUMIDITY_REF_2000_2025.csv", parse_dates=["date"], **KW)[["date", "dep", "humidity_mean"]]
       .rename(columns={"humidity_mean": "humidity"}))

day = (deaths.merge(temp[["date", "dep", "tmean", "rr"]], on=["date", "dep"])
       .merge(wind, on=["date", "dep"], how="left").merge(hum, on=["date", "dep"], how="left"))
day["year"], day["month"] = day["date"].dt.year, day["date"].dt.month
day["deaths_75"] = day[["deces_F_75-84", "deces_F_85+", "deces_M_75-84", "deces_M_85+"]].sum(axis=1)
pop["pop_75"] = pop[["population_M_75-84", "population_F_75-84", "population_M_85+", "population_F_85+"]].sum(axis=1)
day = day.merge(pop[["year", "dep", "population", "pop_75"]], on=["year", "dep"], how="left")


def add_bins(df, col, edges, labels, right=False):
    b = pd.cut(df[col], edges, right=right, labels=labels)
    return pd.get_dummies(b).reindex(columns=labels, fill_value=0).astype(float)


T_LAB = ["T_lt15", "T_15_20", "T_20_25", "T_25_28", "T_ge28"]
R_LAB = ["R_0", "R_0_3", "R_3_10", "R_10_100", "R_gt100"]
W_LAB = ["W_0_3", "W_3_10", "W_ge10"]
H_LAB = ["H_lt40", "H_40_60", "H_60_80", "H_ge80"]
day = day.join(add_bins(day, "tmean", [-np.inf, 15, 20, 25, 28, np.inf], T_LAB))
day = day.join(add_bins(day, "rr", [-np.inf, 0, 3, 10, 100, np.inf], R_LAB, right=True))
day = day.join(add_bins(day, "wind", [-np.inf, 3, 10, np.inf], W_LAB))
day = day.join(add_bins(day, "humidity", [-np.inf, 40, 60, 80, np.inf], H_LAB))
T_BINS = [b for b in T_LAB if b != "T_15_20"]
WEATHER = [b for b in R_LAB if b != "R_3_10"] + [b for b in W_LAB if b != "W_3_10"] + [b for b in H_LAB if b != "H_60_80"]

summer_day = day[day["month"].isin(SUMMER)]
keys, bins = ["dep", "year", "month"], T_LAB + R_LAB + W_LAB + H_LAB
month_all = (summer_day.groupby(keys).agg(deaths=("deces_total", "sum"), deaths_75=("deaths_75", "sum"),
                                          n_days=("date", "size"), population=("population", "first"),
                                          pop_75=("pop_75", "first"))
             .join(summer_day.groupby(keys)[bins].sum()).reset_index())
month_all[bins] = month_all[bins].mul(30 / month_all["n_days"], axis=0)
month_all["rate"] = month_all["deaths"] / month_all["population"] * 1e5
month_all["rate_75"] = month_all["deaths_75"] / month_all["pop_75"] * 1e5
month_all["dep_month"] = month_all["dep"] + "_" + month_all["month"].astype(str)
month = month_all[~month_all["year"].isin(EXCLUDE_YEARS)].reset_index(drop=True)
FE = ("dep_month", "year")


# ---------------------------------------------------------------- estimator (Analysis_v4, 0.5)
def demean(X, groups, w, tol=1e-8, max_iter=500):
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


def fe_ols(df, y, xs, fe=FE, weight="population", cluster=("dep",)):
    d = df.dropna(subset=[y, weight] + xs).reset_index(drop=True)
    xs = [x for x in xs if d[x].std() > 0]
    w = d[weight].to_numpy(float)
    M = demean(d[[y] + xs].to_numpy(float), [pd.factorize(d[g])[0] for g in fe], w)
    res = sm.WLS(M[:, 0], pd.DataFrame(M[:, 1:], columns=xs), weights=w).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster[0]])[0]})
    res.n = len(d)
    return res


def cell(r, v):
    if v not in r.params:
        return ""
    p = r.pvalues[v]
    return f"{r.params[v]:.3f}{'***' if p < .01 else '**' if p < .05 else '*' if p < .1 else ''} ({r.bse[v]:.3f})"


# ---------------------------------------------------------------- Z variables (Analysis_v4, 6.0b)
hc = pd.read_csv(f"{DATA}/hospital_capacity_2000_2025.csv", dtype={"dep": str})
inc = pd.read_csv(f"{DATA}/income_dep_2000_2025.csv", dtype={"dep": str})
area = pd.read_csv(f"{DATA}/dep_info.csv", dtype={"dep": str}).set_index("dep")["area_km2"]
apl = pd.read_csv(f"{DATA}/APL/apl_mg_dep_2022_2024.csv", dtype={"dep": str})
tour = pd.read_csv(f"{DATA}/tourism/tourism_beds_dep_2023.csv", dtype={"dep": str}).set_index("dep")
TOURIST10 = tour.sort_values("rank").index[:10].tolist()     # 10 départements with most tourist beds per resident
pop_y = month_all.groupby(["dep", "year"])[["population", "pop_75"]].first().reset_index()

Zraw = (hc.assign(gp=hc["gp_independent_per100k"] + hc["gp_salaried_per100k"],
                  beds_med=hc["beds_medecine_per100k"])[["dep", "year", "gp", "beds_med"]]
        .merge(pop_y, on=["dep", "year"])
        .merge(inc[["dep", "year", "disposable_median"]].rename(columns={"disposable_median": "income"}),
               on=["dep", "year"], how="left")
        .merge(apl[["dep", "year", "apl_mg"]], on=["dep", "year"], how="left")
        .sort_values(["dep", "year"]))
Zraw["share75"] = Zraw["pop_75"] / Zraw["population"] * 100
Zraw["density"] = Zraw["population"] / Zraw["dep"].map(area)
Zraw["log_dens"] = np.log(Zraw["density"])
Zraw["income"] = Zraw.groupby("dep")["income"].ffill()          # income ends in 2021: last value carried forward
Zraw = Zraw[Zraw["year"].between(2012, 2024)].reset_index(drop=True)

ZV = ["gp", "beds_med", "share75", "log_dens", "income", "apl_mg"]
Z_LAB = {"gp": "GPs per 100,000", "beds_med": "Medicine beds per 100,000", "share75": "Share aged 75+",
         "log_dens": "Population density (log)", "income": "Median disposable income", "apl_mg": "APL (GP accessibility)"}
by_y = Zraw.groupby("year")[ZV]
Zyear = Zraw[["dep", "year"]].join((Zraw[ZV] - by_y.transform("mean")) / by_y.transform("std"))   # main
Zpool = Zraw[["dep", "year"]].join((Zraw[ZV] - Zraw[ZV].mean()) / Zraw[ZV].std())                # robustness
Z2012 = Zyear[Zyear["year"] == 2012].set_index("dep")[ZV]                                          # robustness

HOT2 = ("T_25_28", "T_ge28")
hx = lambda h, z: f"{h}_x_{z}"


def add_inter(df, Zt=None, fixed=None):
    out = df.copy()
    out["T_hot"] = out["T_25_28"] + out["T_ge28"]
    if fixed is not None:
        for z in ZV:
            out["z_" + z] = out["dep"].map(fixed[z])
    else:
        out = out.merge(Zt.assign(year=Zt["year"] + 1).rename(columns={z: "z_" + z for z in ZV}),
                        on=["dep", "year"], how="inner")
    for h in HOT2 + ("T_hot",):
        for z in ZV:
            out[hx(h, z)] = out[h] * out["z_" + z]
    return out


sample = month[month["year"].between(2013, 2025)]
mz = add_inter(sample, Zt=Zyear)


def het(zs, df=None, y="rate", weight="population", main=True, hots=HOT2):
    df = mz if df is None else df
    zalone = ["z_" + z for z in zs if main]
    return fe_ols(df, y, ["T_lt15", "T_20_25"] + list(hots) + WEATHER + [hx(h, z) for h in hots for z in zs] + zalone,
                  weight=weight)


# ---------------------------------------------------------------- results
ALL = ["gp", "share75", "log_dens", "income"]
base = het([])
alone = {z: het([z]) for z in ALL}
joint = het(ALL)
m_apl = mz[mz["year"].between(2023, 2025)]
r_gp_apl, r_apl = het(ALL, df=m_apl), het(["apl_mg"] + ALL[1:], df=m_apl)

SD_GP = Zraw.groupby("year")["gp"].std().mean()              # one SD of GPs (average over years)
SD = {z: Zraw.groupby("year")[z].std().mean() for z in ["gp", "share75", "income", "apl_mg"]}
N_MONTHS = len(mz)

# ---------------------------------------------------------------- tables
def table_variables():
    """Table: the variables of this section (values 2012–2024, 95 départements)."""
    rows = [("GPs per 100,000", "gp", "DREES (RPPS)", "Access to care (main measure)", "{:.0f}"),
            ("Share aged 75+ (%)", "share75", "INSEE", "Control", "{:.1f}"),
            ("Population density (inhabitants per km²)", "density", "INSEE", "Control (log in the model)", "{:.0f}"),
            ("Median disposable income (€ per year)", "income", "INSEE (Filosofi)", "Control", "{:,.0f}"),
            ("Medicine beds per 100,000", "beds_med", "DREES (SAE)", "Robustness", "{:.0f}"),
            ("APL: GP consultations per resident and year", "apl_mg", "DREES (2022–2024 only)", "Robustness", "{:.1f}")]
    out = {}
    tb = tour["tourist_beds_per100"]
    for lab, z, src, role, f in rows:
        s = Zraw[z].dropna()
        out[lab] = {"Mean": f.format(s.mean()), "Lowest": f.format(s.min()), "Highest": f.format(s.max()),
                    "Source": src, "Role": role}
    out["Tourist beds per 100 residents (2023)"] = {"Mean": f"{tb.mean():.0f}", "Lowest": f"{tb.min():.0f}",
                                                     "Highest": f"{tb.max():.0f}", "Source": "INSEE", "Role": "Robustness"}
    return pd.DataFrame(out).T


def table_H1():
    rows = {}
    for z in ALL:
        for h, lab in [("T_25_28", "× day 25–28 °C"), ("T_ge28", "× day ≥ 28 °C")]:
            rows[(Z_LAB[z], lab)] = {"One at a time": cell(alone[z], hx(h, z)), "All four together": cell(joint, hx(h, z))}
    rows[("Hot day, average département", "day 25–28 °C")] = {"One at a time": "", "All four together": cell(joint, "T_25_28")}
    rows[("Hot day, average département", "day ≥ 28 °C")] = {"One at a time": "", "All four together": cell(joint, "T_ge28")}
    return pd.DataFrame(rows).T


def table_H2():
    checks = {
        "Main model (all four together)": (joint, "gp", HOT2),
        "GPs alone": (alone["gp"], "gp", HOT2),
        "Both hot bins merged (≥ 25 °C)": (het(ALL, hots=("T_hot",)), "gp", ("T_hot",)),
        "Z compared over all years (not within years)": (het(ALL, df=add_inter(sample, Zt=Zpool)), "gp", HOT2),
        "Z fixed in 2012": (het(ALL, df=add_inter(sample, fixed=Z2012), main=False), "gp", HOT2),
        "Without Île-de-France": (het(ALL, df=mz[~mz["dep"].isin(IDF)]), "gp", HOT2),
        "Without the 10 most touristic départements": (het(ALL, df=mz[~mz["dep"].isin(TOURIST10)]), "gp", HOT2),
        "Medicine beds instead of GPs": (het(["beds_med"] + ALL[1:]), "beds_med", HOT2),
        "Summers 2023–2025, GPs": (r_gp_apl, "gp", HOT2),
        "Summers 2023–2025, APL instead of GPs": (r_apl, "apl_mg", HOT2),
    }
    out = {}
    for n, (r, z, hots) in checks.items():
        if hots == ("T_hot",):
            out[n] = {"× day 25–28 °C": "", "× day ≥ 28 °C": "", "× any day ≥ 25 °C": cell(r, hx("T_hot", z))}
        else:
            out[n] = {"× day 25–28 °C": cell(r, hx("T_25_28", z)), "× day ≥ 28 °C": cell(r, hx("T_ge28", z)),
                      "× any day ≥ 25 °C": ""}
        out[n]["Observations"] = f"{r.n:,}"
    return pd.DataFrame(out).T


# ---------------------------------------------------------------- figures
def figure_where():
    """Figure: where is heat deadlier? One at a time vs. all four together."""
    order = ALL[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True, sharex=True)
    for ax, (h, title) in zip(axes, [("T_25_28", "A day at 25–28 °C"), ("T_ge28", "A day ≥ 28 °C")]):
        ax.axvline(0, color=GREY, lw=1)
        for lab, col, off, get in [("one at a time", BLUE, 0.14, lambda z: alone[z]),
                                   ("all four together", RED, -0.14, lambda z: joint)]:
            for i, z in enumerate(order):
                r, v = get(z), hx(h, z)
                ax.errorbar(r.params[v], i + off, xerr=1.96 * r.bse[v], fmt="o", ms=7, capsize=4, color=col,
                            mfc=col if r.pvalues[v] < 0.05 else "white", label=lab if i == 0 else None)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    axes[0].set_yticks(range(len(order)), [Z_LAB[z] for z in order])
    axes[0].legend(frameon=False, loc="lower left", fontsize=8.5)
    fig.suptitle("Where is heat deadlier? Change in the effect of one hot day in a département 1 SD above the others",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.supxlabel("Extra deaths per 100,000 in the month (95% CI; left of 0 = smaller heat effect; filled = p < 0.05)",
                  fontsize=9.5, color=INK)
    plt.tight_layout()
    fig.savefig(f"{FIG}/fig_het_where.png", dpi=200)
    plt.show()


def figure_gps():
    """Figure: effect of one hot day with few, average and many GPs (all four together)."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    V = joint.cov_params()
    zs = np.array([-1, 0, 1])
    for h, col, off, lab in [("T_25_28", ORANGE, -0.1, "Day at 25–28 °C"), ("T_ge28", RED, 0.1, "Day ≥ 28 °C")]:
        x = hx(h, "gp")
        eff = joint.params[h] + zs * joint.params[x]
        se = np.sqrt(V.loc[h, h] + zs ** 2 * V.loc[x, x] + 2 * zs * V.loc[h, x])
        ax.errorbar(np.arange(3) + off, eff, yerr=1.96 * se, fmt="o", ms=7, capsize=4, color=col, label=lab)
        for p, v in zip(np.arange(3) + off, eff):
            ax.annotate(f"{v:.2f}", (p, v), textcoords="offset points", xytext=(8, -3), color=INK, fontsize=8.5)
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xticks(range(3), [f"Few GPs\n(−1 SD, about −{SD_GP:.0f})", "Average", f"Many GPs\n(+1 SD, about +{SD_GP:.0f})"])
    ax.set_xlim(-0.4, 2.5)
    ax.set_ylabel("Extra deaths per 100,000 in the month\nfor one hot day (vs 15–20 °C), 95% CI")
    ax.set_title("More GPs do not consistently reduce the heat effect\n"
                 "Same age, density and income; summers 2013–2025", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    plt.tight_layout()
    fig.savefig(f"{FIG}/fig_het_gps.png", dpi=200)
    plt.show()
