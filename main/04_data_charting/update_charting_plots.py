"""Redraw the original charting plots with the original and the new studies.

The plotting style follows workflow_plots.py and scalability_bar_plots.py.
By default, use the repository's Table 1 data. Pass the highlighted manuscript
to rebuild those categories from source.

Usage: python update_charting_plots.py [OUTPUT_DIR [MANUSCRIPT_TEX]]
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from search_update import DATA, LEGACY_SELECTED_DATASET, OUTPUT, normal_title, read_csv

DEST = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "figs" / "update_2025"
DEST.mkdir(parents=True, exist_ok=True)
MANUSCRIPT = Path(sys.argv[2]) if len(sys.argv) > 2 else None

ITEM_LABELS = {"journalArticle": "Journal article", "conferencePaper": "Conference paper",
               "preprint": "Preprint", "bookSection": "Book chapter"}
JOURNAL_SHORT = {
    "IEEE Transactions on Geoscience and Remote Sensing": "IEEE TGRS",
    "Journal of Computational Physics": "JCP",
    "Geophysics": "Geophysics",
    "Acta Geophysica": "Acta Geophysica",
    "Geophysical Journal International": "GJI",
}


def code_equation(text):
    t = text.casefold()
    if "drill-string" in t:
        return "Drill-string"
    if "biot" in t:
        return "Biot–squirt"
    if "marchenko" in t:
        return "Marchenko"
    if "local plane-wave" in t:
        return "Local plane-wave"
    if "eikonal" in t or "fast marching" in t:
        return "Eikonal"
    if "helmholtz" in t:
        return "Elastic Helmholtz" if "elastic" in t else "Helmholtz"
    if "acoustic and elastic" in t:
        return "Acoustic and Elastic"
    if "elastic" in t or "elastodynamic" in t:
        return "Elastic"
    if "acoustic" in t:
        return "Acoustic"
    return "Not coded"


# 1D appears only as auxiliary trace coding or as the comparison baseline.
DIMENSION_OVERRIDES = {
    "2D acoustic velocity inversion with 1D trace autoencoding.": "2D",
    "2D Vs image prediction compared with ensembles of 1D MASW profiles.": "2D",
}


def code_dimensionality(text):
    if text in DIMENSION_OVERRIDES:
        return DIMENSION_OVERRIDES[text]
    dims = [d for d in ("1D", "2D", "3D") if re.search(rf"\b{d}\b", text)]
    return " and ".join(dims) or "Not reported"


def code_data(text):
    t = re.sub(r"real and imaginary|real earth", "", text.casefold())
    if re.search(r"\b(real|field|observed|laboratory)\b", t):
        return "Both"
    return "Synthetic"


def code_framework(text):
    first = text.split(".")[0]
    if first.casefold().startswith("not ") or first.startswith(("Deepwave", "cuDNN")):
        return "Not reported"
    names = [n for n in ("TensorFlow", "PyTorch", "Keras", "MATLAB", "scikit-learn") if n.casefold() in first.casefold()]
    return " and ".join(names) or "Not reported"


def code_standard_method(text):
    if re.search(r"spectral.element|\bSEM\b|SALVUS|AxiSEM", text, re.IGNORECASE):
        return "SEM"
    if re.search(r"pseudospectral|k.wave", text, re.IGNORECASE):
        return "PS"
    # Deepwave propagates wavefields with finite differences.
    if re.search(r"finite.?difference|\bFD\b|devito|deepwave", text, re.IGNORECASE):
        return "FD"
    return "Other"


def chart_search_additions():
    studies = [row for row in read_csv(OUTPUT / "verified_provisional_studies.csv")
               if row["Original study"] == "False"]
    versions = {row["Record ID"]: row for row in read_csv(OUTPUT / "figure_publication_versions.csv")}
    rows = []
    for study in studies:
        version = versions.get(study["Record ID"], {})
        published = bool(version.get("Published DOI"))
        rows.append({
            "Record ID": study["Record ID"],
            "Title": study["Title"],
            "Problem Type": study["Problem Type"],
            "Publication Year": int(version["Published year"] if published else study["Publication Year"]),
            "Item Type": version["Published type"] if published else study["Item Type"],
            "Source": version["Published source"] if published else study["Source"],
            "Version used": "published version" if published else "assessed version",
            "Equation": code_equation(study["Equation"]),
            "Dimensionality": code_dimensionality(study["Dimensionality"]),
            "Data": code_data(study["Data type"]),
            "ML framework": code_framework(study["Framework"]),
            "Standard method": code_standard_method(study["Numerical baseline"]),
        })
    publications = pd.DataFrame(rows)
    publications["Source"] = publications["Source"].replace(
        {"Journal of Geophysical Research Solid Earth": "Journal of Geophysical Research: Solid Earth"})
    return publications


def table1_chart(path):
    def strip(cell):
        cell = re.sub(r"\\(?:nw|revstart|revend)\b(?:\{\})?", "", cell)
        return cell.replace("{", "").replace("}", "").strip()

    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not re.match(r"\s*(?:\\nw\{)?\d+\}?\s*&\s*\\(?:new)?(?:study)?(?:ref|cite)\{", line):
            continue
        cells = line.rstrip().removesuffix("\\\\").split("&")
        architecture, equation = cells[2], cells[4]
        framework = re.search(r"\\fw\{([^}]*)\}", architecture)
        method = re.search(r"\\sm\{([^}]*)\}", equation)
        data = strip(cells[6])
        rows.append({
            "Table number": int(strip(cells[0])),
            "Citation key": re.search(r"\\(?:new)?(?:study)?(?:ref|cite)\{([^}]+)\}", cells[1]).group(1),
            "Problem Type": strip(cells[3]),
            "Equation": strip(re.sub(r"\\sm\{[^}]*\}", "", equation)),
            "Dimensionality": strip(cells[5]),
            "Data": {"Synthetic": "Synthetic", "Real": "Real", "Synthetic and real": "Both"}[data],
            "ML framework": framework.group(1) if framework else "Not reported",
            "Standard method": method.group(1) if method else "Not reported",
        })
    table = pd.DataFrame(rows)
    if table.empty or table["Table number"].tolist() != list(range(1, len(table) + 1)):
        raise ValueError("Table 1 must contain consecutive study numbers")
    return table


publication_columns = ["Citation key", "Publication Year", "Item Type", "Source"]
if MANUSCRIPT is None:
    chart = pd.read_csv(OUTPUT / "table1_chart_categories.csv")
    publications = pd.read_csv(DATA / "selected_piml_wave_propagation_seismology_review_dataset.csv")
    identity_columns = ["Table number", "Citation key", "Problem Type"]
    if not chart[identity_columns].equals(publications[identity_columns]):
        raise ValueError("The charting categories and selected studies must agree in Table 1 order")
else:
    chart = table1_chart(MANUSCRIPT)
    original = pd.read_csv(LEGACY_SELECTED_DATASET)
    new_publications = chart_search_additions()
    added = pd.read_csv(OUTPUT / "added_studies.csv")
    study_keys = {row["Record ID"]: row["Citation key"]
                  for row in read_csv(OUTPUT / "table1_new_study_numbers.csv")}
    original_keys = set(chart["Citation key"]) - set(study_keys.values()) - set(added["Citation key"])
    bibliography = MANUSCRIPT.with_name("sn-bibliography.bib").read_text(encoding="utf-8")
    entries = re.split(r"(?m)^@\w+\{([^,]+),", bibliography)
    title_keys = {}
    for key, entry in zip(entries[1::2], entries[2::2]):
        if key in original_keys:
            title = re.search(r"(?im)^\s*title\s*=\s*\{(.*)\}\s*,?\s*$", entry)
            if title:
                title_keys[normal_title(title.group(1))] = key
    # The original dataset used the preprint title for FWIGAN.
    fwigan_preprint = "Revisit Geophysical Imaging in A New View of Physics-informed Generative Adversarial Learning"
    title_keys[normal_title(fwigan_preprint)] = "yang_fwigan_2023"
    publications = pd.concat([
        original.assign(**{"Citation key": original["Title"].map(lambda title: title_keys.get(normal_title(title)))})[publication_columns],
        new_publications.assign(**{"Citation key": new_publications["Record ID"].map(study_keys)})[publication_columns],
        added[publication_columns],
    ], ignore_index=True)
    table_keys = set(chart["Citation key"])
    publication_keys = set(publications["Citation key"].dropna())
    if table_keys != publication_keys or publications["Citation key"].isna().any():
        raise ValueError(f"Publication metadata does not match Table 1; missing: {table_keys - publication_keys}; "
                         f"extra: {publication_keys - table_keys}; unmatched titles: "
                         f"{original.loc[~original['Title'].map(normal_title).isin(title_keys), 'Title'].tolist()}")
    new_publications.to_csv(OUTPUT / "charting_update_dataset.csv", index=False)
    chart.to_csv(OUTPUT / "table1_chart_categories.csv", index=False)

selected_publications = chart[["Citation key", "Problem Type"]].merge(
    publications[publication_columns], on="Citation key", validate="one_to_one")
print("Table 1 rows", len(chart))

color_forward = '#b9cbe0ff'
color_inverse = '#d6d6d683'

# Publications per year and problem type. Studies addressing both problems are
# counted in both bars.
expanded = selected_publications.assign(
    **{"Problem Type": selected_publications["Problem Type"].str.split(" and ")}).explode("Problem Type")
expanded["Problem Type"] = expanded["Problem Type"].str.capitalize()
year_counts = (
    expanded
    .groupby(["Publication Year", "Problem Type"])
    .size()
    .unstack(fill_value=0)
    .sort_index()
)
years = year_counts.index.to_numpy()
forward_vals = year_counts["Forward"].to_numpy()
inverse_vals = year_counts["Inverse"].to_numpy()
x = np.arange(len(years))
bar_width = 0.4

item_type_counts = (
    selected_publications["Item Type"].map(ITEM_LABELS)
    .value_counts()
    .reindex(["Journal article", "Conference paper", "Preprint", "Book chapter"], fill_value=0)
)

journal_articles = selected_publications[selected_publications["Item Type"] == "journalArticle"]
top_publications = journal_articles["Source"].value_counts()
# Keep the original labels when counts tie with another journal.
top_publications = top_publications.sort_values(
    ascending=False, key=lambda s: s * 10 + s.index.isin(list(JOURNAL_SHORT)).astype(int), kind="stable").head(4)
journal_short = [JOURNAL_SHORT.get(name, name) for name in top_publications.index]
top_publication_values = top_publications.values
print("years", dict(zip(years.tolist(), zip(forward_vals.tolist(), inverse_vals.tolist()))))
print("item types", item_type_counts.to_dict())
print("top journals", dict(zip(journal_short, top_publication_values.tolist())))

fig = plt.figure(figsize=(6.0, 4.2))
gs = GridSpec(2, 2, height_ratios=[1.3, 1], width_ratios=[1, 1.4], figure=fig)
# Spacing of the panels in the published workflow figure
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.95, hspace=0.80, wspace=0.45)

ax1 = fig.add_subplot(gs[0, :])
ax1.bar(x - bar_width / 2, forward_vals, width=bar_width, color=color_forward, label="Forward")
ax1.bar(x + bar_width / 2, inverse_vals, width=bar_width, color=color_inverse, label="Inverse")
ax1.set_xticks(x)
ax1.set_xticklabels(years)
ax1.set_xlim(-0.5, len(years) - 0.5)
ax1.set_ylabel("Number of publications", fontsize=8)
ax1.set_xlabel("Year", fontsize=8)
ax1.tick_params(axis='both', labelsize=8)
ax1.legend(frameon=False, fontsize=8, loc='upper left')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

ax2 = fig.add_subplot(gs[1, 0])
item_order = np.argsort(item_type_counts.values, kind="stable")
ax2.barh(item_type_counts.index[item_order], item_type_counts.values[item_order], color=color_inverse)
ax2.set_title("Document types", fontsize=8)
ax2.set_xlabel("Number of publications", fontsize=8)
ax2.tick_params(axis='x', labelsize=8)
ax2.tick_params(axis='y', labelsize=8)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

ax3 = fig.add_subplot(gs[1, 1])
journal_order = np.argsort(top_publication_values, kind="stable")
ax3.barh(np.array(journal_short)[journal_order], np.array(top_publication_values)[journal_order], color=color_inverse)
ax3.set_title("Top journals", fontsize=8)
ax3.set_xlabel("Number of publications", fontsize=8)
ax3.tick_params(axis='x', labelsize=8)
ax3.tick_params(axis='y', labelsize=7)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax2.invert_yaxis()
ax3.invert_yaxis()
for ext in ("svg", "pdf"):
    plt.savefig(DEST / f"item_types_and_publications_per_year.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

# Formulation, dimensionality and data type, as in scalability_bar_plots.py
df = chart


def count(column, pattern):
    return df[column].dropna().str.contains(pattern, case=False, regex=True).sum()


wave_eq_counts = [count("Equation", r"\bAcoustic\b"),
                  count("Equation", r"\bElastic\b"), count("Equation", r"\bHelmholtz\b")]
dim_counts = [count("Dimensionality", r"\b1D\b"), count("Dimensionality", r"\b2D\b"),
              count("Dimensionality", r"\b3D\b")]
data_counts = [count("Data", r"Synthetic"), count("Data", r"Real"), count("Data", r"Both")]
ml_counts = [count("ML framework", r"TensorFlow"), count("ML framework", r"PyTorch|Pytorch")]
std_counts = [count("Standard method", r"\bFD\b|Finite Difference"),
              count("Standard method", r"\bSEM\b|Spectral Element")]
print("formulation", wave_eq_counts, "dimensionality", dim_counts, "data", data_counts)
print("frameworks", ml_counts, "standard methods", std_counts)

color_blue = '#b9cbe0ff'
color_blue_2 = '#c7d0daff'
color_gray = '#d6d6d683'

fig = plt.figure(figsize=(6.5, 2.0))
gs = GridSpec(1, 3, width_ratios=[1, 1, 1], figure=fig)
fig.subplots_adjust(left=0.07, right=0.98, bottom=0.30, top=0.95, wspace=0.35)
ax1 = fig.add_subplot(gs[0, 0])
ax1.bar(["Acoustic", "Elastic", "Helmholtz"], wave_eq_counts, color=color_blue)
ax1.set_title("Formulation", fontsize=8)
ax1.set_ylabel("Number of publications", fontsize=8)
ax1.tick_params(axis='x', rotation=25, labelsize=8)
ax1.tick_params(axis='y', labelsize=8)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax2 = fig.add_subplot(gs[0, 1])
ax2.bar(["1D", "2D", "3D"], dim_counts, color=color_blue_2)
ax2.set_title("Dimensionality", fontsize=8)
ax2.tick_params(axis='both', labelsize=8)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax3 = fig.add_subplot(gs[0, 2])
ax3.bar(["Synthetic only", "Real only", "Both"], data_counts, color=color_gray)
ax3.set_title("Data type", fontsize=8)
ax3.tick_params(axis='x', rotation=15, labelsize=8)
ax3.tick_params(axis='y', labelsize=8)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
for ext in ("svg", "pdf"):
    plt.savefig(DEST / f"equation_dimensionality_data_type.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)

fig = plt.figure(figsize=(2.8, 4.0))
gs = GridSpec(2, 1, height_ratios=[1, 1], figure=fig)
fig.subplots_adjust(left=0.18, right=0.97, bottom=0.10, top=0.95, hspace=0.7)
ax1 = fig.add_subplot(gs[0, 0])
ax1.bar(["TensorFlow", "PyTorch"], ml_counts, color=color_blue, width=0.6)
ax1.set_title("Machine learning frameworks", fontsize=8)
ax1.set_ylabel("Number of publications", fontsize=7)
ax1.tick_params(axis='x', labelsize=7)
ax1.tick_params(axis='y', labelsize=7)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax2 = fig.add_subplot(gs[1, 0])
ax2.bar(["Finite differences", "Spectral elements"], std_counts, color=color_gray, width=0.6)
ax2.set_title("Standard numerical methods", fontsize=8)
ax2.set_ylabel("Number of publications", fontsize=7)
ax2.tick_params(axis='x', labelsize=7)
ax2.tick_params(axis='y', labelsize=7)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
for ext in ("svg", "pdf"):
    plt.savefig(DEST / f"frameworks_methods.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)
