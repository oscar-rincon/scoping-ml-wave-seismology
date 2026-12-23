"""Audit search records and render the verified, provisional study update."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from search_update import DATA, OUTPUT, normal_doi, normal_title, read_csv, write_csv, wos_limit


SOURCE_NAMES = ("OpenAlex", "Scopus", "Web of Science")
# Row numbers of the new studies in Table 1 of the manuscript
TABLE_NUMBERS = OUTPUT / "table1_new_study_numbers.csv"
SELECTION = OUTPUT / "new_study_selection.csv"
REVIEWER_LISTED = OUTPUT / "reviewer_listed_studies.csv"
STUDY_TYPES = {
    "article", "journalarticle", "conference-paper", "conference paper", "conferencepaper", "proceedings paper",
    "conference-abstract", "preprint", "book-chapter", "booksection", "book chapter",
}
SCREEN_FIELDS = (
    "Record ID", "Title", "Author", "Publication Year", "Item Type", "Source", "DOI",
    "Problem Type", "Decision", "Reason", "Equation", "Numerical baseline",
    "Efficiency evidence", "Training data", "Hardware", "Accuracy", "Training cost",
    "Inference cost", "Generalisation", "Code/data", "Bias category",
    "Evidence locations", "PDF file", "Identity note", "Architecture", "Framework",
    "Dimensionality", "Data type", "Version group",
)


def document_type(value):
    token = value.casefold().replace(" ", "").replace("-", "")
    if token in {"article", "journalarticle", "articleauthormanuscript"}:
        return "journalArticle"
    if token in {"conferencepaper", "proceedingspaper", "conferenceabstract"}:
        return "conferencePaper"
    if token in {"bookchapter", "booksection"}:
        return "bookSection"
    if token == "preprint":
        return "preprint"
    raise ValueError(f"Unrecognized assessed document type: {value}")


def source_rows():
    rows = []
    for source, filename in (
        ("OpenAlex", "OpenAlex_seismic_waves_both.csv"),
        ("Scopus", "Scopus_seismic_waves_both.csv"),
    ):
        for index, raw in enumerate(read_csv(DATA / filename)):
            rows.append({
                "Record ID": f"{source}-archive-{index}", "Title": raw["Title"],
                "DOI": normal_doi(raw["DOI"]), "Publication Year": raw["Publication Year"],
                "Item Type": raw["Item Type"], "Language": raw["Language"],
                "Author": raw["Author"], "Source": raw["Publication Title"],
                "Database": source, "Search batch": "original archived export",
                "Date note": "", "Early Access Date": "",
            })
    for raw in json.loads((OUTPUT / "openalex_2025_records.json").read_text(encoding="utf-8")):
        rows.append({
            "Record ID": raw["id"], "Title": raw["title"], "DOI": normal_doi(raw["doi"] or ""),
            "Publication Year": str(raw["publication_year"]), "Item Type": raw["type"],
            "Language": raw["language"] or "", "Author": "", "Source": "",
            "Database": "OpenAlex", "Search batch": "2025 update", "Date note": "",
            "Early Access Date": "",
        })
    for raw in read_csv(OUTPUT / "scopus_2025_export.csv"):
        rows.append({
            "Record ID": raw["EID"], "Title": raw["Title"], "DOI": normal_doi(raw["DOI"]),
            "Publication Year": raw["Year"], "Item Type": raw["Document Type"],
            "Language": raw["Language of Original Document"], "Author": raw["Author full names"],
            "Source": raw["Source title"], "Database": "Scopus", "Search batch": "2025 update",
            "Date note": "", "Early Access Date": "",
        })
    for raw in read_csv(OUTPUT / "wos_records.csv"):
        rows.append({
            **raw, "Record ID": raw["WoS ID"], "Database": "Web of Science",
            "Search batch": "2018-2025 update", "Date note": wos_limit(raw),
        })
    return rows


def filter_reason(row):
    year = int(row["Publication Year"])
    early = re.search(r"\b(\d{4})$", row.get("Early Access Date", ""))
    if not (2018 <= year <= 2025 or early and 2018 <= int(early[1]) <= 2025):
        return "outside publication window"
    if not {value.strip() for value in row["Item Type"].casefold().split(";")} & STUDY_TYPES:
        return "document type outside limits"
    if row["Language"].casefold() not in {"", "en", "english"}:
        return "non-English metadata"
    return ""


def assign_record_keys(rows):
    title_dois = defaultdict(set)
    for row in rows:
        if row["DOI"]:
            title_dois[normal_title(row["Title"])].add(normal_doi(row["DOI"]))
    keys = []
    for row in rows:
        doi = normal_doi(row["DOI"])
        title = normal_title(row["Title"])
        possible = title_dois[title]
        if doi:
            key = "doi:" + doi
        elif len(possible) == 1:
            key = "doi:" + next(iter(possible))
        else:
            key = "title:" + title
        keys.append(key)
    return keys


def audit_search():
    raw = source_rows()
    for row in raw:
        row["Filter reason"] = filter_reason(row)
        row["Language verification"] = ("not recorded in archived export" if not row["Language"]
                                        else "recorded")
    retained = [row for row in raw if not row["Filter reason"]]
    candidates = read_csv(OUTPUT / "candidates.csv")
    additions = [{
        **row, "Record ID": row["OpenAlex ID"] or "candidate-doi:" + row["DOI"],
        "Database": "", "Search batch": row["Retrieval routes"], "Date note": "",
        "Early Access Date": "", "Filter reason": filter_reason(row),
    } for row in candidates]
    all_rows = retained + additions
    keys = assign_record_keys(all_rows)
    source_sets = {name: set() for name in SOURCE_NAMES}
    master = {}
    for row, key in zip(all_rows, keys):
        row["Record key"] = key
        if row["Database"]:
            source_sets[row["Database"]].add(key)
        record = master.setdefault(key, {
            "Record key": key, "Title": row["Title"], "DOI": row["DOI"],
            "Publication Year": row["Publication Year"], "Item Type": row["Item Type"],
            "Language": row["Language"],
            "Early Access Date": row.get("Early Access Date", ""),
            "Date note": row.get("Date note", ""),
            "Author": row["Author"], "Source": row["Source"], "Record IDs": set(),
            "Databases": set(), "Retrieval routes": set(), "PDF file": "",
            "PDF status": "", "Abstract": "", "Filter reason": row["Filter reason"],
        })
        record["Record IDs"].add(row["Record ID"])
        record["Retrieval routes"].add(row["Search batch"])
        if row["Database"]:
            record["Databases"].add(row["Database"])
            record["Filter reason"] = ""
        if row.get("PDF file"):
            for field in ("PDF file", "PDF status"):
                record[field] = row[field]
        if row.get("Abstract"):
            record["Abstract"] = row["Abstract"]
        for field in ("Author", "Source", "PDF status", "Language", "Early Access Date", "Date note"):
            if not record[field] and row.get(field):
                record[field] = row[field]
    for record in master.values():
        record["Language verification"] = "recorded" if record["Language"] else "not recorded"
        for field in ("Record IDs", "Databases", "Retrieval routes"):
            record[field] = " | ".join(sorted(record[field]))
    fields = list(dict.fromkeys(field for row in raw for field in row))
    write_csv(OUTPUT / "database_record_audit.csv",
              [{field: row.get(field, "") for field in fields} for row in raw], fields)
    write_csv(OUTPUT / "screening_registry.csv", list(master.values()), list(next(iter(master.values()))))
    sizes = Counter(row["Database"] for row in raw)
    limits = Counter(row["Database"] for row in retained)
    memberships = Counter(" | ".join(name for name in SOURCE_NAMES if key in source_sets[name])
                          for key in set.union(*source_sets.values()))
    edges = read_csv(OUTPUT / "snowballing_round1_edges.csv")
    report = {
        "count_unit": "exported bibliographic records, DOI deduplicated",
        "export_rows": dict(sizes), "retained_export_rows": dict(limits),
        "unique_source_records": {name: len(values) for name, values in source_sets.items()},
        "database_union": sum(memberships.values()), "database_venn": dict(memberships),
        "all_candidate_union": len(master),
        "registry_filter_failures": sum(bool(row["Filter reason"]) for row in master.values()),
        "snowballing_edges": len(edges),
        "snowballing_metadata_records": sum("snowballing" in row["Retrieval routes"]
                                           for row in master.values()),
        "missing_citation_metadata": len(json.loads(
            (OUTPUT / "search_log.json").read_text())["snowballing"]["references_without_metadata"]),
        "screening_complete": False,
        "version_note": "Different DOIs are retained as separate records unless a publication version is verified",
        "archive_note": "Original exports contain 154 and 125 rows. Historical hit counts 163 and 142 are not re-created.",
    }
    (OUTPUT / "review_update_counts.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return source_sets, list(master.values()), report


def load_screening(directory):
    filenames = ("legacy-screened.csv", "earlier-screened.csv", "recent-screened.csv")
    rows = []
    for filename in filenames:
        path = directory / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing completed evidence batch: {path}")
        rows.extend({field: row.get(field, "") for field in SCREEN_FIELDS}
                    for row in read_csv(path))
    candidates = {row["OpenAlex ID"].split("/")[-1]: row
                  for row in read_csv(OUTPUT / "candidates.csv") if row["OpenAlex ID"]}
    decisions = json.loads((directory / "additional-decisions.json").read_text(encoding="utf-8"))
    additional = []
    for identifier, evidence in decisions.items():
        candidate = candidates[identifier]
        row = {field: candidate.get(field, "") for field in SCREEN_FIELDS}
        row.update({"Record ID": identifier, **evidence})
        additional.append(row)
    write_csv(OUTPUT / "additional-screened.csv", additional, list(SCREEN_FIELDS))
    rows.extend(additional)
    overrides_path = directory / "screening-overrides.json"
    if overrides_path.exists():
        overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
        for row in rows:
            identifier = row["Record ID"].split("/")[-1]
            if identifier in overrides:
                original_note = row["Identity note"]
                row.update(overrides[identifier])
                row["Identity note"] = original_note + " " + row.get("Correction note", "")
                row.pop("Correction note", None)
    workspace = Path(__file__).resolve().parents[3]
    for row in rows:
        path = Path(row["PDF file"])
        options = [path] if path.is_absolute() else [DATA.parent / path, workspace / path]
        found = [option for option in options if option.is_file()]
        if not found:
            raise FileNotFoundError(f"Evidence PDF unavailable: {row['Record ID']}: {path}")
        row["PDF file"] = str(found[0].resolve())
    return validate_screening(rows)


def validate_screening(rows):
    ids = [row["Record ID"].split("/")[-1] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("A study was screened more than once")
    if any(row["Decision"] not in {"eligible", "excluded", "uncertain"} for row in rows):
        raise ValueError("Unexpected screening decision")
    for row in rows:
        if row["Decision"] == "eligible":
            row["Item Type"] = document_type(row["Item Type"])
            if not 2018 <= int(row["Publication Year"]) <= 2025:
                raise ValueError(f"Eligible version outside date limits: {row['Record ID']}")
            if row["Problem Type"] not in {"Forward", "Inverse", "Forward and inverse"}:
                raise ValueError(f"Unsupported eligible problem type: {row['Record ID']}")
    return rows


def provisional_studies(screened):
    # The 40 original studies are retained as included in the first revision.
    eligible = [row for row in screened
                if row["Decision"] == "eligible" or row["Record ID"].startswith("legacy-")]
    by_title = defaultdict(list)
    for row in eligible:
        by_title[normal_title(row["Title"])].append(row)
    for rows in by_title.values():
        if len(rows) > 1:
            dois = {normal_doi(row["DOI"]) for row in rows}
            groups = {row.get("Version group", "") for row in rows}
            if not (len(dois) == 1 and "" not in dois or len(groups) == 1 and "" not in groups):
                raise ValueError(f"Publication versions require identity verification: {rows[0]['Title']}")
    grouped = defaultdict(list)
    for row in eligible:
        doi = normal_doi(row["DOI"])
        group = row.get("Version group", "")
        key = "version:" + group if group else ("doi:" + doi if doi else "title:" + normal_title(row["Title"]))
        grouped[key].append(row)
    included = []
    versions = []
    for title, rows in grouped.items():
        rows.sort(key=lambda row: (
            row["Item Type"].casefold() not in {"article", "journalarticle", "journal article"},
            not row["Record ID"].startswith("legacy-"), row["Record ID"]))
        chosen = dict(rows[0])
        chosen["Study key"] = hashlib.sha256(title.encode()).hexdigest()[:12]
        chosen["Original study"] = str(any(row["Record ID"].startswith("legacy-") for row in rows))
        included.append(chosen)
        for other in rows[1:]:
            versions.append({
                "Retained ID": chosen["Record ID"], "Version ID": other["Record ID"],
                "Title": chosen["Title"], "Retained DOI": chosen["DOI"],
                "Version DOI": other["DOI"],
                "Match basis": "same DOI" if normal_doi(other["DOI"]) == normal_doi(chosen["DOI"])
                else "confirmed publication-version group",
            })
    included.sort(key=lambda row: (int(row["Publication Year"]), row["Title"]))
    return included, versions


def tex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_\allowbreak{}", "{": r"\{", "}": r"\}",
        "/": r"/\allowbreak{}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "\u2212": "-", "\u00d7": r"\ensuremath{\times}",
        "\u2264": r"\ensuremath{\leq}", "\u2265": r"\ensuremath{\geq}",
        "\u2248": r"\ensuremath{\approx}", "\u2192": r"\ensuremath{\rightarrow}",
        "\u03b1": r"\ensuremath{\alpha}", "\u03b2": r"\ensuremath{\beta}",
        "\u03b4": r"\ensuremath{\delta}", "\u03bb": r"\ensuremath{\lambda}",
        "\u03b7": r"\ensuremath{\eta}",
        "\u03c3": r"\ensuremath{\sigma}", "\u2202": r"\ensuremath{\partial}",
        "\u2010": "-", "\u2011": "-", "\u202f": " ", "\u2009": " ",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def supplement(screened, included, not_added, counts, destination):
    text = [r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[margin=22mm]{geometry}
\usepackage{booktabs,longtable,array,enumitem}
\setlength{\tabcolsep}{4pt}
\usepackage[dvipsnames]{xcolor}
\usepackage[hidelinks]{hyperref}
\setlist[description]{style=nextline,leftmargin=1.5em,itemsep=0.25em}
\setlength{\emergencystretch}{3em}
\title{Search update and eligibility evidence\\
\large Physics-informed machine learning for seismic wave modeling}
\author{}
\date{Search export: 6 December 2026. Study window: 2018--2025.}
\begin{document}
\maketitle
\section{Status and retained criteria}
This document reports the complementary search: the 2025 update of
OpenAlex and Scopus, the 2018--2025 Web of Science search, the first round
of citation snowballing and the studies suggested by the reviewer. The
original 40 studies are retained as included in the first revision and
were not rescreened. The criteria below were applied to the records of
the complementary search. Green marks eligible records. Red marks
unresolved assessments. Unavailable full texts are not treated as
exclusions.

Eligible studies must concern seismic wave modeling or a linked inverse
problem, use machine learning linked to a specified governing PDE, and
include both a numerical-method comparison and quantitative or supported
qualitative computational-efficiency evidence. English publications in
2018--2025 are considered, including journal articles, proceedings,
preprints and book chapters. Early Access in 2025 is retained with its
later final-publication date recorded.

Numerical simulations supplying training labels alone do not establish
a numerical-method comparison. Accuracy-only comparisons, comparisons
solely with other learned models, and generic promises of acceleration
do not establish the efficiency criterion. Supported qualitative evidence
must identify the numerical comparator and explain an evaluated reduction
in operations, storage or repeated solves. It is distinguished from
measured runtime. Equal-hardware and equal-error timing are not additional
eligibility requirements, but their absence limits interpretation.
Eikonal studies are identified as first-arrival, high-frequency
approximations rather than full-wavefield models. ``Not extracted''
and missing reporting fields do not imply that a study never reports them.

\section{Searches and auditable record accounting}
The original Boolean terms were not broadened or changed:
\begin{quote}\small\ttfamily\raggedright
("machine learning" OR "deep learning" OR "neural networks") AND\\
("seismic" OR "seismology") AND "wave equation" AND\\
(modeling OR modelling OR model OR simulation)
\end{quote}
OpenAlex uses title and abstract. Scopus uses title, abstract and keywords.
Both were updated for 2025. Web of Science Core Collection uses Topic,
including title, abstract, author keywords and Keywords Plus:
\begin{quote}\small\ttfamily\raggedright
TS=("machine learning" OR "deep learning" OR "neural networks")\\
AND TS=("seismic" OR "seismology") AND TS=("wave equation")\\
AND TS=(modeling OR modelling OR model OR simulation)\\
AND PY=(2018-2025)
\end{quote}
The SEG Library was not searched because access was unavailable.
The original search counts (163 and 142 records, reduced to 134 and
108 after the restrictions) are kept as reported. The update adds the
2025 OpenAlex and Scopus records and the Web of Science records.
Records were matched by DOI and, when a DOI was missing, by normalized
title. The same rule was applied to the original exports. The original
figure reported 165 merged records because the Scopus export contains
two entries for the same article (DOI 10.1029/2021JB023120) whose
titles differ only in capitalization (``Physics-Informed Neural
Networks (PINNs) for Wave Propagation and Full Waveform Inversions'').
These entries are now counted once, which gives 164 unique original
records. The original Venn regions are therefore 57, 77 and 30 instead
of 57, 77 and 31. The 40 selected studies do not include this article
and are unchanged. The arXiv and journal versions of ``Deep learning
seismic substructure detection using the Frozen Gaussian
approximation'' have different DOIs and remain separate records.
\begin{center}
\begin{tabular}{lrrr}\toprule
Source & Records found & After restrictions & In Venn diagram\\\midrule
OpenAlex & 195\textsuperscript{a} & 165\textsuperscript{a} & 165 \\
Scopus & 183\textsuperscript{a} & 146\textsuperscript{a,b} & 145 \\
Web of Science & 94\textsuperscript{c} & 87 & 87 \\
\bottomrule\end{tabular}\end{center}
\noindent\textsuperscript{a}Original search and 2025 update: OpenAlex 163 + 32 and 134 + 31, Scopus 142 + 41 and 108 + 38.\\
\textsuperscript{b}Includes the two original entries for the same article, counted once after de-duplication.\\
\textsuperscript{c}Search without restrictions. The export after the language and document-type restrictions contains 88 records.
The restrictions removed the OpenAlex 2025 conference abstract, two
Chinese and one Persian Scopus 2025 records, and six non-English (four
Chinese and two Korean) and one review Web of Science records.

The database union contains 223 records, 164 from the original search and 59 from the update. Its mutually exclusive Venn regions are:
\begin{description}
\item[OpenAlex] 59 records.
\item[OpenAlex | Scopus] 53 records.
\item[OpenAlex | Scopus | Web of Science] 48 records.
\item[OpenAlex | Web of Science] 5 records.
\item[Scopus] 24 records.
\item[Scopus | Web of Science] 20 records.
\item[Web of Science] 14 records.
\end{description}
"""]
    text.append(
        f"The first citation round contains {counts['snowballing_edges']} edges from "
        "38 resolved original seeds. Two seeds remain unresolved, and "
        f"{counts['missing_citation_metadata']} cited identifiers lack metadata. "
        f"The combined registry has {counts['all_candidate_union']} records, of which "
        f"{counts['registry_filter_failures']} fail metadata limits. These are not "
        "full-text exclusions. "
        f"The full-text assessment of the complementary search covers {counts['assessed_pdfs']} PDF records: "
        f"{counts['decisions'].get('eligible', 0)} eligible, "
        f"{counts['decisions'].get('excluded', 0)} excluded and "
        f"{counts['decisions'].get('uncertain', 0)} unresolved. "
        f"{counts['unassessed_within_limits']} registry records within metadata limits "
        "have not been assessed. These are mainly snowballing candidates. Decisions on "
        "new studies remain to be checked by a second author. Five reviewer-suggested "
        "studies that do not meet the cost-comparison criterion are listed in "
        "Table~1 for context only. They are not included in the study counts or plots.\n"
    )
    text.append(r"\section{Reviewer-suggested studies and later examples}" + "\n")
    reviewer_ids = [
        ("Richardson (2018)", "W2785000966"), ("Sun et al. (2020)", "W2983807332"),
        ("Zhu et al. (2021)", "W3012414209"),
        ("Song, Alkhalifah and Waheed (2021)", "W3047035577"),
        ("Song and Alkhalifah (2022)", "W3153949322"),
        ("Moseley et al. (2020), wave-equation PINN", "W3035842227"),
        ("Rasht-Behesht et al. (2022)", "W4226244456"), ("Ren et al. (2024)", "W4388626883"),
        ("O'Brien et al. (2023)", "W4315701818"), ("Kong et al. (2025)", "W4413077856"),
        ("Perrone et al., 2025 preprint", "W4415282114"),
    ]
    separately_listed = {
        row["Record ID"].split("/")[-1]: row
        for row in read_csv(REVIEWER_LISTED)
    }
    by_id = {row["Record ID"].split("/")[-1]: row for row in screened}
    for label, identifier in reviewer_ids:
        text.append(f"\\subsection*{{{tex_escape(label)}}}\n")
        row = by_id.get(identifier)
        if row is None:
            if identifier != "W2983807332":
                raise ValueError(f"Missing reviewer assessment: {identifier}")
            text.append(r"""\textcolor{BrickRed}{Unresolved: the exact full text was not available.}
The target is ``A theory-guided deep-learning formulation and optimization
of seismic waveform inversion'', DOI 10.1190/geo2019-0138.1.
It is not substituted with ``Extrapolated full-waveform inversion''
or with the related 2019 conference paper.
""")
            continue
        if identifier in separately_listed:
            status = "Listed for context only"
            colour = "black"
        else:
            status = row["Decision"].capitalize()
            colour = "ForestGreen" if row["Decision"] == "eligible" else (
                "BrickRed" if row["Decision"] == "uncertain" else "black")
        text.append(f"\\textcolor{{{colour}}}{{{tex_escape(status)}}}. "
                    f"{tex_escape(row['Title'])}. {tex_escape(row['Reason'])} "
                    f"{tex_escape(row['Evidence locations'])}\n\n")
    new = [row for row in included if row["Original study"] == "False"]
    numbers = {row["Record ID"]: row["Table number"] for row in read_csv(TABLE_NUMBERS)}
    new.sort(key=lambda row: int(numbers[row["Record ID"]]))
    text.append(f"\\section{{New studies meeting the criteria ({len(new)})}}\n"
                "Numbers are the row numbers in Table 1 of the manuscript. "
                "The CSV gives the same fields in machine-readable form.\n")
    for row in new:
        text.append(f"\\subsection*{{\\raggedright\\textcolor{{ForestGreen}}"
                    f"{{{numbers[row['Record ID']]}: {tex_escape(row['Title'])}}}}}\n"
                    r"\begin{description}" + "\n")
        for field in ("Author", "Publication Year", "Item Type", "Source", "DOI", "Problem Type",
                      "Equation", "Numerical baseline", "Efficiency evidence", "Training data",
                      "Hardware", "Accuracy", "Training cost", "Inference cost", "Generalisation",
                      "Code/data", "Architecture", "Framework", "Dimensionality", "Data type",
                      "Bias category", "Evidence locations", "PDF file", "Identity note"):
            value = row[field] or "Not extracted or not assigned in this assessment."
            text.append(f"\\item[{tex_escape(field)}] {tex_escape(value)}\n")
        text.append(r"\end{description}" + "\n")
    reasons = {row["Record ID"]: row["Reason"] for row in read_csv(SELECTION)}
    text.append(f"\\section{{Eligible studies not added in this revision ({len(not_added)})}}\n"
                "We did not add studies based on the eikonal or Marchenko equations. "
                "Other eligible studies were not added when their cost evidence was less "
                "directly comparable. The reasons for each decision are listed below.\n"
                r"\begin{description}" + "\n")
    for row in sorted(not_added, key=lambda row: (int(row["Publication Year"]), row["Title"])):
        text.append(f"\\item[{tex_escape(row['Title'])}] {tex_escape(reasons[row['Record ID']])}\n")
    text.append(r"\end{description}" + "\n")
    text.append(r"\section{Reviewer-suggested studies listed for context}"
                "\nThese five studies are listed in Table~1 as "
                "contextual examples. They do not meet the stated computational-cost "
                "comparison criterion and are not included in the 53-study counts or plots.\n"
                r"\begin{description}" + "\n")
    for listing in sorted(read_csv(REVIEWER_LISTED), key=lambda row: int(row["Table number"])):
        identifier = listing["Record ID"].split("/")[-1]
        row = by_id.get(identifier)
        if row is None:
            raise ValueError(f"Missing reviewer assessment: {identifier}")
        text.append(f"\\item[Table {listing['Table number']}: "
                    f"{tex_escape(row['Title'])}] "
                    f"{tex_escape(listing['Separate-listing reason'])} "
                    f"Evidence: {tex_escape(row['Evidence locations'])} "
                    f"PDF: {tex_escape(row['PDF file'])}.\n")
    text.append(r"\end{description}" + "\n")
    separately_listed_ids = set(separately_listed)
    text.append(r"\section{Other excluded and unresolved assessed records}" + "\n")
    text.append(r"\small\begin{longtable}{p{0.3\textwidth}p{0.12\textwidth}p{0.51\textwidth}}"
                r"\toprule Study & Decision & Reason and evidence\\\midrule\endhead" + "\n")
    for row in screened:
        if (not row["Record ID"].startswith("legacy-")
                and row["Decision"] != "eligible"
                and row["Record ID"].split("/")[-1] not in separately_listed_ids):
            text.append(f"{tex_escape(row['Title'])} & {tex_escape(row['Decision'])} & "
                        f"{tex_escape(row['Reason'])} {tex_escape(row['Evidence locations'])} \\\\\n")
    text.append(r"""\bottomrule\end{longtable}\normalsize
\section{Files and reproducibility}
The accompanying data directory contains database\_record\_audit.csv,
screening\_registry.csv, fulltext\_screening.csv,
verified\_provisional\_studies.csv, new\_eligible\_studies.csv,
pending\_record\_screening.csv, table1\_new\_study\_numbers.csv,
new\_study\_selection.csv, reviewer\_listed\_studies.csv and
review\_update\_counts.json.
The pending file identifies retrieved records not yet assessed.
The three-source Venn is based on records after the restrictions. The
year, document-type and journal panels of the workflow figure and the
formulation, dimensionality, data, framework and numerical-method plots
use the 40 original studies and the new studies
(charting\_update\_dataset.csv). The
panels use the published version when it was verified
(figure\_publication\_versions.csv), and studies addressing both
problems are counted as forward and inverse. Table dates refer to the
versions actually assessed.
The study-by-study evidence for the 40 original studies and the new
studies is given in the Supplementary Material with the numbers of Table 1.
\end{document}
""")
    (destination / "search_update_supplement.tex").write_text("".join(text), encoding="utf-8")


def manuscript_table(included, path):
    start = "% BEGIN VERIFIED UPDATE TABLE"
    end = "% END VERIFIED UPDATE TABLE"
    manuscript = path.read_text(encoding="utf-8")
    if manuscript.count(start) != 1 or manuscript.count(end) != 1:
        raise ValueError("Expected one marked manuscript evidence table")
    tables = []
    bibliography = []
    existing = {}
    source_bib = (path.parent / "sn-bibliography.bib").read_text(encoding="utf-8")
    for entry in re.split(r"(?m)^@\w+\{", source_bib)[1:]:
        doi = re.search(r'(?mi)^\s*doi\s*=\s*[{\"]([^}\"]+)', entry)
        year = re.search(r'(?mi)^\s*year\s*=\s*[{\"]?(\d{4})', entry)
        if doi and year:
            existing.setdefault((normal_doi(doi[1]), year[1]), entry.split(",", 1)[0].strip())
    for offset in range(0, len(included), 6):
        tables.append(r"""\begin{table*}
\begingroup
\scriptsize\sffamily
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.15}
""")
        if offset:
            tables.append(r"\addtocounter{table}{-1}" + "\n")
        caption = f"Verified provisional evidence set ({len(included)} studies)"
        if offset:
            caption += ", continued"
        tables.append(f"\\caption{{\\revstart {caption}. "
                      "Years and document types refer to the assessed versions. "
                      "Numerical baselines, costs and PDF locations are detailed in the "
                      "separate search-update supplement.\\revend}\n")
        if not offset:
            tables.append(r"\label{tab:evidence}" + "\n")
        tables.append(r"""\begin{tabularx}{\textwidth}{@{}L{0.5cm} L{2.6cm} L{1.4cm} Y Y L{1.5cm}@{}}
\toprule
No. & Reference & Problem & Governing formulation & Architecture & Dim. and data\\
\midrule
""")
        for index, row in enumerate(included[offset:offset + 6], offset + 1):
            prior_key = existing.get((normal_doi(row["DOI"]), row["Publication Year"]))
            key = prior_key or "update-" + row["Record ID"].split("/")[-1]
            cells = [
                str(index), r"\citep{" + key + "}", tex_escape(row["Problem Type"]),
                tex_escape(compact_equation(row["Equation"])),
                tex_escape(compact_architecture(row["Architecture"])),
                tex_escape(compact_dimension(row["Dimensionality"])) + r"\newline "
                + tex_escape(compact_data(row["Data type"])),
            ]
            tables.append(" & ".join(cells) + r" \\" + "\n")
            if prior_key:
                continue
            authors = row["Author"].replace(" | ", " and ")
            kind = "article" if row["Item Type"] == "journalArticle" else "misc"
            bibliography.append(
                f"@{kind}{{{key},\n  author = {{{tex_escape(authors)}}},\n"
                f"  title = {{{tex_escape(row['Title'])}}},\n"
                f"  year = {{{row['Publication Year']}}},\n"
                f"  journal = {{{tex_escape(row['Source'])}}},\n"
                f"  doi = {{{row['DOI']}}},\n"
                f"  note = {{{tex_escape(row['Item Type'])}, version assessed in the provisional update}}\n"
                "}\n"
            )
        tables.append(r"\bottomrule\end{tabularx}\endgroup\end{table*}" + "\n")
    before, remainder = manuscript.split(start)
    _, after = remainder.split(end)
    path.write_text(before + start + "\n" + "".join(tables) + end + after, encoding="utf-8")
    (path.parent / "search_update_references.bib").write_text(
        "\n".join(bibliography), encoding="utf-8")


def compact_equation(value):
    lower = value.casefold()
    for token, label in (("eikonal", "Eikonal"), ("marchenko", "Marchenko"),
                         ("squirt", "Biot-squirt"), ("plane-wave", "Local plane-wave"),
                         ("drill-string", "Drill-string wave / ODE")):
        if token in lower:
            return label
    if "poro" in lower:
        return "Elastic / poroelastic"
    if "elastic" in lower or "elastodynamic" in lower:
        return "Elastic Helmholtz" if "helmholtz" in lower else "Elastic"
    if "helmholtz" in lower:
        return "Acoustic Helmholtz"
    if "acoustic" in lower:
        return "Acoustic"
    return value if len(value) <= 70 else "See supplementary evidence"


def compact_architecture(value):
    lower = value.casefold()
    for pattern, label in (
        (r"mifno|multiple-input", "MIFNO"), (r"u-no|u-shaped neural operator", "U-NO"),
        (r"fno|fourier neural operator", "FNO"), (r"graph.*mixture", "Graph MDN"),
        (r"mixture density", "Mixture density network"), (r"pinn|physics.informed", "PINN"),
        (r"gan|generative", "Generative prior"), (r"rnn|recurrent", "RNN"),
        (r"u-net|unet", "U-Net"), (r"fcn|fully convolutional", "FCN"),
        (r"cnn|convolution", "CNN"), (r"encoder.decoder", "Encoder-decoder"),
    ):
        if re.search(pattern, lower):
            return label
    return value if value and len(value) <= 70 else "See supplementary evidence"


def compact_dimension(value):
    dimensions = sorted(set(re.findall(r"\b[123]D\b", value)))
    return " / ".join(dimensions) if dimensions else (
        value if len(value) <= 30 else "See supplement")


def compact_data(value):
    synthetic = "synthetic" in value.casefold()
    field = bool(re.search(r"\b(field|experimental)\b", value, re.IGNORECASE))
    if synthetic or field:
        return "Synthetic and field" if synthetic and field else ("Synthetic" if synthetic else "Field")
    return value if len(value) <= 35 else "See supplement"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    evidence = parser.add_mutually_exclusive_group()
    evidence.add_argument("--evidence", type=Path)
    evidence.add_argument("--screened-csv", type=Path)
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--manuscript", type=Path)
    args = parser.parse_args()
    source_sets, registry, counts = audit_search()
    if args.evidence is None and args.screened_csv is None:
        print(json.dumps(counts, indent=2))
        return
    screened = (load_screening(args.evidence) if args.evidence else
                validate_screening(read_csv(args.screened_csv)))
    included, versions = provisional_studies(screened)
    # Eligible new studies are added to Table 1 only when listed in TABLE_NUMBERS.
    added = {row["Record ID"] for row in read_csv(TABLE_NUMBERS)}
    not_added = [row for row in included if row["Original study"] == "False"
                 and row["Record ID"] not in added]
    included = [row for row in included if row["Original study"] == "True"
                or row["Record ID"] in added]
    write_csv(OUTPUT / "fulltext_screening.csv", screened, list(screened[0]))
    write_csv(OUTPUT / "verified_provisional_studies.csv", included, list(included[0]))
    write_csv(OUTPUT / "new_eligible_studies.csv", [
        row for row in included if row["Original study"] == "False"], list(included[0]))
    if versions:
        write_csv(OUTPUT / "assessed_publication_versions.csv", versions, list(versions[0]))
    assessed_ids = {row["Record ID"].split("/")[-1] for row in screened}
    assessed_dois = {normal_doi(row["DOI"]) for row in screened if row["DOI"]}
    pending = [
        row for row in registry if not row["Filter reason"]
        and not {value.split("/")[-1] for value in row["Record IDs"].split(" | ")} & assessed_ids
        and normal_doi(row["DOI"]) not in assessed_dois
    ]
    write_csv(OUTPUT / "pending_record_screening.csv", pending, list(registry[0]))
    complementary = [row for row in screened if not row["Record ID"].startswith("legacy-")]
    counts.update({
        "assessed_pdfs": len(complementary),
        "decisions": dict(Counter(row["Decision"] for row in complementary)),
        "eligible_records": sum(row["Decision"] == "eligible" for row in complementary),
        "original_studies": len(screened) - len(complementary),
        "verified_provisional_studies": len(included),
        "new_verified_studies": sum(row["Original study"] == "False" for row in included),
        "eligible_not_added": len(not_added),
        "reviewer_suggested_listed_separately": len(read_csv(REVIEWER_LISTED)),
        "unassessed_within_limits": len(pending),
        "publication_years": dict(Counter(row["Publication Year"] for row in included)),
        "problem_types": dict(Counter(row["Problem Type"] for row in included)),
        "document_types": dict(Counter(row["Item Type"] for row in included)),
        "remaining_record_screening": "pending",
    })
    (OUTPUT / "review_update_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    if args.supplement:
        supplement(screened, included, not_added, counts, args.supplement)
    if args.manuscript:
        manuscript_table(included, args.manuscript)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
