# APL to general practitioners (DREES) – data cleaning

**What it is.** The *Accessibilité potentielle localisée* (APL, local potential accessibility) is computed by DREES for every French municipality. It is the number of GP consultations, home visits and teleconsultations a resident can access per year, given (1) the GPs located within reach, weighted by travel time, (2) how much each GP actually works, and (3) the age structure of the population (older people need more consultations).

**Source.** DREES, data.drees dataset 530 "L'accessibilité potentielle localisée (APL)", file *Indicateur d'APL aux médecins généralistes.xlsx* (downloaded 14 Dec 2026). Sheets APL 2022, APL 2023, APL 2024 (same method for the three years). Field: self-employed GPs, some GPs with a special practice, and GPs salaried in health centres; France excluding Mayotte.

**Steps (`build_apl.py`).**
1. Read the three yearly sheets, keep commune rows (INSEE code with 5 characters), stack them in long format → `apl_mg_commune_2022_2024.csv` (about 35,000 communes × 3 years, all original columns).
2. Département = first two characters of the commune code; Corsica (2A, 2B) merged into one département "20", as in our panel. Overseas départements (97x) dropped.
3. Département value = mean of the commune APL **weighted by the standardised population** (`pop_std`), as DREES prescribes in the file notes. → `apl_mg_dep_2022_2024.csv`, 95 départements × 3 years, no missing values.

**Columns of `apl_mg_dep_2022_2024.csv`.**

| Column | Meaning |
|---|---|
| `dep`, `year` | département code (as in the panel), APL year |
| `apl_mg` | APL to all GPs (consultations per resident per year) |
| `apl_mg_65` | APL to GPs aged 65 or less (the version DREES uses in its headline figures) |
| `pop_std`, `pop_tot` | standardised and total population of the département in the APL file |
| `n_communes` | number of communes |
| `share_pop_apl_lt_2_5` | share of residents living in a commune with APL < 2.5 (extra column, can be dropped) |

**Checks.**
- France 2024, our weighting: 3.72 (all GPs) and 3.26 (GPs ≤ 65). DREES reports 3.3 for 2024, which matches the ≤ 65 version.
- Correlation with our GP density per 100,000 (`hospital_capacity`): 0.85 (2022), 0.85 (2023), 0.83 (2024).
- Lowest départements 2024: Cher (18), Seine-et-Marne (77), Eure-et-Loir (28), Val-d'Oise (95), Essonne (91). Highest: Paris (75), Bas-Rhin (67), Hautes-Alpes (05), Gironde (33), Bouches-du-Rhône (13).

**Limits.**
- Only 2022–2024 in this file (one method). With Z lagged one year, APL covers the summers 2023–2025 only. Earlier years (2015–2022) exist in another DREES file with a different method and are not comparable year to year.
- APL is defined for residents of a commune; travel across département borders is already included (unlike GP density).
