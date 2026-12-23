# Data charting

![Document types and publications per year for the 60 included studies](figs/update_2025/item_types_and_publications_per_year.svg)

This section contains the scripts used to generate the figures presented in the scoping review. 
The provided code was developed to process and visualize the metadata and annotations collected during the review process.

The metadata corresponds to the publications identified during the literature search and includes information such as:
- document type,
- publication year,
- title,
- publication source/journal,
- and other bibliographic information.

In addition, the dataset includes annotations extracted during the manual reading and screening of the selected publications. These annotations were used for the qualitative analysis and categorization presented in the review.

The repository also includes the code used to generate the word cloud analysis. However, the full-text documents of the publications are not provided due to copyright restrictions. The word cloud figure presented in the paper was generated using the full-text content of the selected publications. To demonstrate the use of the provided code, examples based on publicly available metadata fields (such as abstracts and keywords) are included instead.

The scripts are intended to ensure transparency and reproducibility of the data analysis workflow, allowing users to reproduce the figures using the provided metadata and example text inputs.

## Current study datasets

- [`selected_piml_wave_propagation_seismology_review_dataset.csv`](data/selected_piml_wave_propagation_seismology_review_dataset.csv)
  contains the 60 studies in manuscript Table 1 order. `Table number` and
  `Citation key` link each row to the manuscript; publication metadata refers
  to the cited versions.
- [`extracted_data_scoping_review_ml_wave_propagation_seismology.xlsx`](data/extracted_data_scoping_review_ml_wave_propagation_seismology.xlsx)
  uses the same study numbers in the `Question` column. It retains the existing
  reading notes, uses Table 1 for the coded fields, and draws annotations for
  the 20 added rows from the current supplement. Blank annotation cells in
  those rows indicate fields that were not filled from the supplement.
- [`selected_piml_wave_propagation_seismology_review_seeds.csv`](data/selected_piml_wave_propagation_seismology_review_seeds.csv)
  is the original 40-study snapshot used by the search update and the historical
  figure metadata workflow. The legacy `dataset_generation.py` exports to this
  file rather than overwriting the current 60-study CSV.

## Search update through 2025

Run `python search_update.py collect` from this directory to retrieve 2025
OpenAlex records using the original Boolean query in the title and abstract
fields. The query terms are unchanged. The script also collects first-round
backward and forward citation candidates from the 40 studies in
`data/selected_piml_wave_propagation_seismology_review_seeds.csv`.
Public DOI and title metadata are used to resolve the seeds. Unresolved seeds
are recorded for manual checking rather than replaced with approximate matches.
Charted and retrieved publication years are recorded separately because a
preprint and its journal version can have different dates.

Results are saved under `data/search_update_2025/`:

- `candidates.csv` contains metadata, retrieval routes, duplicate indicators,
  pending screening status, and PDF download details.
- `snowballing_round1_edges.csv` records the seed, candidate, direction, and round
  for each citation link. Forward candidates are limited to 2018-2025.
  Backward references outside that period remain recorded and are flagged in
  the candidate table.
- `seed_resolution.csv` records exact-title seed resolution and version dates.
- `seed_identifier_checks.csv` records verified primary-source links between
  preprints and journal DOIs when the exported identifier is not indexed.
- `search_log.json` and `requests.jsonl` record the query, retrieval dates, and
  incomplete sources. `records.json` preserves the retrieved OpenAlex records.
  The raw `api_responses/` cache is local and is not included in the repository.

The 2025 Scopus records come from a manual export saved as
`data/search_update_2025/scopus_2025_export.csv`. The export uses the same query
in TITLE-ABS-KEY with PUBYEAR = 2025 and is limited to English articles,
conference papers and book chapters. `collect` matches Scopus records to OpenAlex
by DOI and then by exact normalised title. It writes
`scopus_openalex_2025_overlap.csv` and keeps Scopus records not found in OpenAlex
for manual PDF retrieval.

The Web of Science Core Collection search for 2018-2025 used the same Boolean
terms in the Topic field (title, abstract, author keywords, and Keywords Plus).
Run `python search_update.py merge-wos /path/to/savedrecs.xls` after collection
to merge a full-record export (`xlrd` is required for `.xls`). The command
retains English articles, proceedings papers, and book chapters, including
records whose Early Access date falls within the window even if their final
publication year is later. `wos_records.csv` contains the normalized export and
`wos_record_audit.csv` records each original year, Early Access date, filter
result, and overlap. Matching uses DOI first and exact normalized title only
when a DOI is missing. An exact title with differing DOIs is not enough to
merge journal and preprint records. Collection reapplies the saved WoS export.
The unrestricted WoS export (94 records) is kept as
`data/search_update_2025/wos_export_unrestricted.xls` and gives the
"records found" value of the workflow figure. The six records that are not in
the restricted export are non-English (four Chinese and two Korean).
The SEG Library was not searched because institutional access was unavailable.

Run `python search_update.py download` to retrieve PDFs from public open-access
URLs reported by OpenAlex. This step requires `pdfinfo` and validates that each
download is a readable PDF. Files are stored in `data/search_update_2025/pdfs/`
and ignored by Git. Failures and records without a PDF URL are reported
explicitly in the candidate table. The status column reflects the original
retrieval, not whether the files are present in a fresh checkout. Restore the
local PDF archive before verifying that retrieval. API responses are cached
for resumable collection; reuse a cache only to resume the same search, not
to represent a new search date.
Collection preserves existing screening and PDF statuses for the same DOI.
Downloading processes only rows with `PDF status` set to `pending`. Reset that
field explicitly to retry a failed download after checking its recorded error.
Run `python search_update.py verify` after downloading. This step also requires
`pdftotext` and writes `pdf_identity_checks.csv` with page counts, first-two-page
title and DOI checks, and identical-file indicators. These checks flag files
for review and do not replace manual identity and version verification.

PDF downloads are prioritised for search-update query hits and citation candidates whose
titles or abstracts mention both a seismic/full-waveform/wavefield concept and
a neural/learning/PINN/differentiable/automatic differentiation/autodiff/AdjointNet
concept. This is a download
priority rule, not an inclusion criterion. All retrieved citation metadata
remain available for screening, including records not prioritised for download.
PDF identity, publication version, eligibility, and extracted reporting fields
require manual verification. Newly eligible studies should seed subsequent
snowballing rounds until no further eligible studies are found.
These commands do not change the selected corpus or existing charting annotations.
Use the log and audit for the workflow figure's retrieval and overlap counts,
not for the plots of included studies.

## Screening audit

`review_update.py` reconciles the original archive rows, both 2025 updates and
Web of Science. It uses DOI record units, not the historical title-only union
or unrestricted hit counts that cannot be recovered from the exports.
It keeps journal/preprint DOIs separate unless publication-version identity
has been confirmed. Missing language metadata is flagged for verification.

The numerical-method comparison and computational-efficiency requirements
apply to original and new studies, including inverse problems. Numerical
training labels, accuracy-only comparisons and generic acceleration claims
do not satisfy these requirements. Unavailable full texts or insufficient
verification remain unresolved, not automatically excluded.

The persistent `data/search_update_2025/fulltext_screening.csv` contains the
assessed decisions, reporting fields and PDF evidence locations. Regenerate
the audit and study lists from it with:

```bash
python review_update.py \
  --screened-csv data/search_update_2025/fulltext_screening.csv \
  --supplement /path/to/manuscript-directory
```

Do not pass `--manuscript` to the current manuscript. Table 1 is now written
by hand in the original style, and the new study references are in
`search_update_references.bib` with author-year keys. The `--manuscript`
option expects the old marked verified-table block and `update-` keys. Bibliographic
entries are generated separately. count-dependent narrative text still
requires review when the screening dataset changes.
The provisional audit retains the 40 original studies (`legacy-` rows) and
screens only records from the complementary search. Its
`verified_provisional_studies.csv` holds 58 studies: the original 40 and the
18 selected from 34 eligible new records. `new_study_selection.csv` records
their decisions and reasons, and `table1_new_study_numbers.csv` maps the 18 to
study numbers and citation keys. `reviewer_listed_studies.csv` records the
separately listed reviewer-suggested studies.

The current 60-study manuscript includes two late additions listed in
`added_studies.csv`: Sun et al. (2020), study 10, and the Lehmann et al. CMAME
journal article, study 52. The provisional audit does not include them.
`python supplementary_new_studies.py /path/to/manuscript-directory` exports
the 18 mapped entries, not the complete current study supplement.

The generated outputs include `verified_provisional_studies.csv`,
`new_eligible_studies.csv`, `pending_record_screening.csv`,
`database_record_audit.csv`, `screening_registry.csv` and
`review_update_counts.json`. The working search audit is generated as
`search_update_supplement.tex`. The historical seed snapshot and numbered PDF
extractions are not overwritten by these commands.

`data/search_update_2025/pdfs_needed_for_screening.csv` lists new database
records without a downloaded PDF and unresolved studies that need a specific
full-text version.

Run `python -m unittest test_search_update test_review_update` for focused
merge, date/type, count-reconciliation and publication-version tests.

## Regenerating the current manuscript figures

From this directory, run:

```bash
python update_charting_plots.py
python workflow_figure_update.py
inkscape ../../figures/scheme_workflow_review_update.svg \
  --export-filename=../../figures/scheme_workflow_review_update.pdf
```

The charting script reads the selected-study CSV and `table1_chart_categories.csv`
and writes the [manuscript charts](figs/update_2025/) as SVG and PDF. Studies
addressing both forward and inverse problems are counted in both year series.
To rebuild the categories from manuscript source instead, run
`python update_charting_plots.py figs/update_2025 /path/to/sn-article-highlighted.tex`.
That mode also needs `sn-bibliography.bib` alongside the manuscript.

The [updated workflow](../../figures/scheme_workflow_review_update.svg)
combines the original search, the 2025 update, and the updated chart panels.
Its template is `figs/scheme_workflow_review_template.svg`. The three-database
overlap uses DOI, identical titles, or normalized titles when a DOI is missing.
The Scopus count before restrictions uses `scopus_2025_export_unrestricted.csv`.

## Historical figures

`scalability_bar_plots.py` regenerates the earlier 40-study charts from
`data/extracted_data_scoping_review_ml_wave_propagation_seismology_revised.xlsx`.
It writes to `figs/` and the repository's `figures/` directory, not `figs/update_2025/`.

![Full-text word cloud](figs/wordcloud_fulltext.svg)
