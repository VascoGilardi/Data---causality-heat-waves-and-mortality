"""Tourist beds per 100 residents by département, 2023 (INSEE).

Input : INSEE_capacite_hebergement_touristique_2023.xlsx ("Capacité des communes en hébergement
        touristique en 2023", insee.fr/fr/statistiques/2021703, base-cc-tourisme-2023-geo2023), same folder.
        ../DECES... not needed; population: ../POPULATION_DEP_2000_2025.csv (1 January 2023).
Output: tourism_beds_dep_2023.csv
Beds  : 2 per hotel room + 3 per camping pitch + beds in holiday villages, tourist residences and youth hostels
        (usual conventions). Second homes are not included (not in this INSEE file).
"""
import pandas as pd

t = pd.read_excel("INSEE_capacite_hebergement_touristique_2023.xlsx", sheet_name="COM", header=5,
                  dtype={"CODGEO": str, "DEP": str})
t = t[t["CODGEO"].str.len() == 5]
t["dep"] = t["DEP"].replace({"2A": "20", "2B": "20"})          # Corsica = one département, as in the panel
t = t[~t["dep"].str.startswith("97")]
cols = ["HTCH23", "CPGE23", "VVLIT23", "RTLIT23", "AJCSLIT23"]
t[cols] = t[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
t["beds"] = 2 * t["HTCH23"] + 3 * t["CPGE23"] + t["VVLIT23"] + t["RTLIT23"] + t["AJCSLIT23"]
d = t.groupby("dep")["beds"].sum().to_frame()

pop = pd.read_csv("../POPULATION_DEP_2000_2025.csv", sep=";", decimal=",", dtype={"dep": str}, encoding="utf-8-sig")
d["population_2023"] = pop[pop["year"] == 2023].set_index("dep")["population"]
d["tourist_beds_per100"] = d["beds"] / d["population_2023"] * 100
d["rank"] = d["tourist_beds_per100"].rank(ascending=False).astype(int)
d.sort_values("rank").round(2).to_csv("tourism_beds_dep_2023.csv")
print(d.sort_values("rank").head(10))
