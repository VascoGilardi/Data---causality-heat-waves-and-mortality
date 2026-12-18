# Dying in the Heat: Hot Days Kill in France, but Can Access to Health Care Protect You?

Group project for MGT-499 (EPFL), December 2026, by Can Karakus, Sophia Friedrich and Vasco Gilardi.

We estimate how much one more hot day raises mortality in the 95 departments of metropolitan France (summers 2000–2025, without 2003) and test whether better access to general practitioners reduces the deadly effect of heat.

## The report

**[`Eagle_Notebook_DataScience.ipynb`](Eagle_Notebook_DataScience.ipynb)** is the article. Open it and choose *Run All*; it runs from top to bottom in about two minutes.

The notebook also runs on its own, outside this repository: it then downloads the helper files, the data and the images from this repository on GitHub.

## Files

| File / folder | Content |
|---|---|
| `Eagle_Notebook_DataScience.ipynb` | the article (main text, figures, tables, appendix, references) |
| `heat_helpers.py` | helper functions used by the report: data loading, regressions with fixed effects and clustered standard errors, tables, maps |
| `het_section.py` | all calculations for the Treatment section (access to GPs) |
| `00_Data_Preparation.ipynb` | builds `panel_month_summer.csv` and `dep_info.csv` from the raw daily files (not needed to run the report) |
| `data/` | raw and prepared data (see the data sources in the report) |
| `assets/` | images used in the report |
| `archive/` | earlier notebooks, figures and drafts, kept for reference |

## Data sources

Deaths and population: INSEE · Weather: Météo-France · Air pollution: European Environment Agency · GPs: DREES (RPPS) · Access to GPs (APL): DREES · Hospital beds: DREES (SAE) · Income: INSEE (Filosofi) · Tourist beds: INSEE. Full references are listed at the end of the report.
