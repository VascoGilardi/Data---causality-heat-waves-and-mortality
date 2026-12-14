"""Build département-level APL (DREES) to general practitioners, 2022-2024.

Input : Indicateur_APL_medecins_generalistes_DREES.xlsx (DREES "Indicateur d'APL aux médecins généralistes.xlsx", data.drees dataset 530), same folder.
Output: apl_mg_commune_2022_2024.csv (all communes, all columns, long format)
        apl_mg_dep_2022_2024.csv     (95 mainland départements x 3 years)
Run   : python build_apl.py   (from data/APL/)
"""
import numpy as np
import pandas as pd

SRC = "Indicateur_APL_medecins_generalistes_DREES.xlsx"   # DREES file, renamed without accents/apostrophe
COLS = ["codgeo", "commune", "apl_mg", "apl_mg_65", "apl_mg_62", "apl_mg_60", "pop_std", "pop_tot"]

frames = []
for sheet in pd.ExcelFile(SRC).sheet_names:
    if not sheet.startswith("APL"):              # skip the "Paramètres" sheet
        continue
    d = pd.read_excel(SRC, sheet_name=sheet, header=None, skiprows=10, dtype={0: str}).iloc[:, :8]
    d.columns = COLS
    d = d[d["codgeo"].astype(str).str.match(r"^\w{5}$")]       # keep commune rows only
    d.insert(0, "year", int(sheet.split()[-1]))
    frames.append(d)
com = pd.concat(frames, ignore_index=True)
for c in COLS[2:]:
    com[c] = pd.to_numeric(com[c], errors="coerce")
com["dep"] = np.where(com["codgeo"].str.startswith("97"), com["codgeo"].str[:3], com["codgeo"].str[:2])
com["dep"] = com["dep"].replace({"2A": "20", "2B": "20"})       # Corsica = one département, as in the panel
com.to_csv("apl_mg_commune_2022_2024.csv", index=False)

def to_dep(g):
    # DREES: a mean APL over communes must be weighted by the standardised population
    w = g["pop_std"]
    return pd.Series({
        "apl_mg": np.average(g["apl_mg"], weights=w),
        "apl_mg_65": np.average(g["apl_mg_65"], weights=w),
        "pop_std": w.sum(),
        "pop_tot": g["pop_tot"].sum(),
        "n_communes": len(g),
        # DREES: shares of population below a threshold use the non-standardised population
        "share_pop_apl_lt_2_5": g.loc[g["apl_mg"] < 2.5, "pop_tot"].sum() / g["pop_tot"].sum(),
    })

dep = (com[~com["dep"].str.startswith("97")]                    # mainland France only, as in the panel
       .groupby(["dep", "year"]).apply(to_dep).reset_index())
dep["n_communes"] = dep["n_communes"].astype(int)
dep.round(4).to_csv("apl_mg_dep_2022_2024.csv", index=False)
print(dep.groupby("year")["apl_mg"].describe().round(2))
