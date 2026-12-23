"""Collect search and citation candidates without changing the review corpus."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


QUERY = (
    '("machine learning" OR "deep learning" OR "neural networks") AND '
    '("seismic" OR "seismology") AND "wave equation" AND '
    '(modeling OR modelling OR model OR simulation)'
)
DATA = Path(__file__).resolve().parent / "data"
LEGACY_SELECTED_DATASET = DATA / "selected_piml_wave_propagation_seismology_review_seeds.csv"
OUTPUT = DATA / "search_update_2025"
WOS_ROUTE = "Web of Science Core Collection query, 2018-2025"
API = "https://api.openalex.org"
SELECT = (
    "id,doi,title,publication_year,publication_date,type,language,"
    "authorships,primary_location,best_oa_location,locations,"
    "abstract_inverted_index,referenced_works,cited_by_count"
)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def normal_title(title):
    text = unicodedata.normalize("NFKD", title).casefold()
    return "".join(char for char in text if char.isalnum())


def normal_doi(doi):
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", doi.strip(),
                  flags=re.IGNORECASE).casefold()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class OpenAlex:
    def __init__(self, output):
        self.output = output
        self.cache = output / "api_responses"
        self.cache.mkdir(parents=True, exist_ok=True)

    def get(self, endpoint, params):
        url = f"{API}/{endpoint}?{urlencode(params)}"
        cache_file = self.cache / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        request = Request(url, headers={"User-Agent": "scoping-ml-wave-seismology/1.0"})
        with (self.output / "requests.jsonl").open("a", encoding="utf-8") as log:
            try:
                with urlopen(request, timeout=90) as response:
                    result = json.load(response)
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
                log.write(json.dumps({"time": timestamp(), "url": url,
                                      "error": str(error)}) + "\n")
                raise
            log.write(json.dumps({"time": timestamp(), "url": url,
                                  "response_file": str(cache_file.relative_to(self.output)),
                                  "count": result.get("meta", {}).get("count")}) + "\n")
        cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result

    def works(self, filters):
        page_number = 1
        records = {}
        expected = None
        while True:
            params = {"filter": filters, "per-page": 100, "select": SELECT}
            if page_number == 1:
                params["cursor"] = "*"
            else:
                params["page"] = page_number
            page = self.get("works", params)
            if expected is None:
                expected = page["meta"]["count"]
                if expected > 10000:
                    raise RuntimeError("More than 10,000 results require authenticated cursor paging")
            previous_count = len(records)
            for record in page["results"]:
                records[record["id"]] = record
            if len(records) == expected or not page["results"]:
                break
            if len(records) == previous_count:
                raise RuntimeError("OpenAlex repeated a results page")
            page_number += 1
            if page_number > 100:
                raise RuntimeError("OpenAlex basic paging limit reached before retrieval completed")
        if len(records) != expected:
            raise RuntimeError(f"Incomplete OpenAlex retrieval: {len(records)} of {expected}")
        return list(records.values())

    def by_ids(self, ids, field="openalex"):
        records = {}
        values = sorted(set(ids))
        for start in range(0, len(values), 50):
            for record in self.works(f"{field}:" + "|".join(values[start:start + 50])):
                records[record["id"]] = record
        return records


def abstract_text(record):
    inverted = record.get("abstract_inverted_index") or {}
    words = {position: word for word, positions in inverted.items() for position in positions}
    return " ".join(words[position] for position in sorted(words))


def metadata_priority(record):
    text = (record["title"] + " " + abstract_text(record)).casefold()
    domain = re.search(r"seism|full.waveform|wavefield", text)
    method = re.search(r"neural|learning|pinn|differentiab|automatic differentiation|autodiff|adjointnet", text)
    return bool(domain and method)


def resolve_seeds(api, seeds, originals):
    by_title = {normal_title(row["Title"]): row for row in originals}
    checks_file = OUTPUT / "seed_identifier_checks.csv"
    checks = {normal_title(row["Seed title"]): row for row in read_csv(checks_file)} \
        if checks_file.exists() else {}
    dois = [normal_doi(by_title[normal_title(seed["Title"])]["DOI"])
            for seed in seeds if by_title.get(normal_title(seed["Title"]), {}).get("DOI")]
    dois.extend(normal_doi(row["Related DOI"]) for row in checks.values())
    records = api.by_ids(dois, field="doi")
    by_doi = {normal_doi(record["doi"]): record for record in records.values()
              if record.get("doi")}
    resolved = {}
    rows = []
    for seed in seeds:
        original = by_title.get(normal_title(seed["Title"]), {})
        doi = normal_doi(original.get("DOI", ""))
        record = by_doi.get(doi)
        check = checks.get(normal_title(seed["Title"]))
        evidence = ""
        if record is None and check:
            record = by_doi.get(normal_doi(check["Related DOI"]))
            if record:
                evidence = check["Evidence URL"]
        if record is None or normal_title(record["title"]) != normal_title(seed["Title"]):
            evidence = ""
            matches = api.works('title.search:"' + seed["Title"] + '"')
            exact = [item for item in matches
                     if normal_title(item["title"]) == normal_title(seed["Title"])]
            record = exact[0] if len(exact) == 1 else None
        status = "resolved_exact_title" if record else "unresolved_requires_manual_check"
        if record and evidence:
            status = "resolved_related_journal_version_exact_title"
        if record:
            resolved[record["id"]] = record
        rows.append({
            "Seed title": seed["Title"], "Charted year": seed["Publication Year"],
            "Export DOI": doi, "OpenAlex ID": record["id"] if record else "",
            "Retrieved DOI": record.get("doi", "") if record else "",
            "Retrieved year": record["publication_year"] if record else "",
            "Resolution status": status, "Resolution evidence": evidence,
        })
        print(f"Seed: {status}: {seed['Title']}", flush=True)
    write_csv(OUTPUT / "seed_resolution.csv", rows, [
        "Seed title", "Charted year", "Export DOI", "OpenAlex ID", "Retrieved DOI",
        "Retrieved year", "Resolution status",
        "Resolution evidence",
    ])
    return resolved, rows


def merge_scopus(api, scopus_rows, openalex_2025):
    """Match Scopus records to OpenAlex by DOI, then by exact normalised title."""
    by_doi = api.by_ids([normal_doi(row["DOI"]) for row in scopus_rows if row["DOI"]],
                        field="doi") if scopus_rows else {}
    by_doi = {normal_doi(record["doi"]): record for record in by_doi.values()
              if record.get("doi")}
    openalex_titles = {normal_title(record["title"]): record for record in openalex_2025}
    openalex_ids = {record["id"] for record in openalex_2025}
    matched = {}
    unmatched = []
    overlap = []
    for row in scopus_rows:
        doi = normal_doi(row["DOI"])
        record = by_doi.get(doi)
        basis = "DOI" if record else ""
        if record is None and normal_title(row["Title"]) in openalex_titles:
            record = openalex_titles[normal_title(row["Title"])]
            basis = "exact title"
        if record:
            matched[record["id"]] = record
        else:
            unmatched.append(row)
        in_openalex_search = bool(record) and record["id"] in openalex_ids
        overlap.append({
            "Title": row["Title"], "DOI": doi, "Scopus EID": row["EID"],
            "Scopus document type": row["Document Type"],
            "OpenAlex ID": record["id"] if record else "",
            "Match basis": basis or "not found in OpenAlex",
            "In Scopus 2025 search": "True",
            "In OpenAlex 2025 search": str(in_openalex_search),
        })
    scopus_ids = set(matched)
    scopus_dois = {normal_doi(row["DOI"]) for row in scopus_rows}
    for record in openalex_2025:
        if record["id"] in scopus_ids or normal_doi(record.get("doi") or "") in scopus_dois:
            continue
        overlap.append({
            "Title": record["title"], "DOI": normal_doi(record.get("doi") or ""),
            "Scopus EID": "", "Scopus document type": "", "OpenAlex ID": record["id"],
            "Match basis": "", "In Scopus 2025 search": "False",
            "In OpenAlex 2025 search": "True",
        })
    return matched, unmatched, overlap


def read_wos_export(path):
    import xlrd

    columns = {
        "UT (Unique WOS ID)": "WoS ID", "Article Title": "Title",
        "DOI": "DOI", "Publication Year": "Publication Year",
        "Early Access Date": "Early Access Date", "Document Type": "Item Type",
        "Language": "Language", "Author Full Names": "Author",
        "Source Title": "Source", "Abstract": "Abstract", "Date of Export": "Date of Export",
    }
    sheet = xlrd.open_workbook(str(path)).sheet_by_index(0)
    header = sheet.row_values(0)
    indexes = {name: header.index(source) for source, name in columns.items()}
    rows = []
    for index in range(1, sheet.nrows):
        raw = sheet.row_values(index)
        if not any(raw):
            continue
        row = {name: str(raw[column]).strip() for name, column in indexes.items()}
        row["Publication Year"] = str(int(raw[indexes["Publication Year"]]))
        row["DOI"] = normal_doi(row["DOI"])
        if not row["WoS ID"] or not row["Title"]:
            raise ValueError(f"Missing WoS ID or title in spreadsheet row {index + 1}")
        rows.append(row)
    if not rows or len({row["WoS ID"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty WoS export with distinct accession numbers")
    return rows


def wos_limit(row):
    if row["Language"].casefold() != "english":
        return "language outside search limits"
    types = {kind.strip().casefold() for kind in row["Item Type"].split(";")}
    if not types & {"article", "proceedings paper", "book chapter"}:
        return "document type outside search limits"
    if 2018 <= int(row["Publication Year"]) <= 2025:
        return "publication year within window"
    date = re.search(r"\b(\d{4})$", row["Early Access Date"])
    if date and 2018 <= int(date[1]) <= 2025:
        return "Early Access within window"
    return "outside publication window"


def publication_matches(row, others):
    doi = normal_doi(row["DOI"])
    if doi:
        matches = [other for other in others if doi == normal_doi(other.get("DOI") or "")]
        if matches:
            return matches, "DOI"
    title = normal_title(row["Title"])
    matches = [other for other in others if (not doi or not other.get("DOI"))
               and title == normal_title(other["Title"])]
    return matches, "exact normalised title" if matches else ""


def merge_wos(wos_rows, previous, records, originals, query_rows, seeds, api):
    dois = [row["DOI"] for row in wos_rows if row["DOI"]]
    if len(dois) != len(set(dois)):
        raise ValueError("Duplicate DOIs in the WoS export require review before merging")
    rows = []
    for old in previous:
        routes = [route for route in old["Retrieval routes"].split(" | ") if route != WOS_ROUTE]
        if routes:
            rows.append(dict(old, **{"Retrieval routes": " | ".join(routes)}))
    base_rows = list(rows)
    fields = list(rows[0])
    previous_wos = [row for row in previous if row["Retrieval routes"] == WOS_ROUTE]
    seed_titles = {normal_title(row["Title"]) for row in seeds}
    original_dois_by_title = {}
    for row in originals:
        if row.get("DOI"):
            original_dois_by_title.setdefault(normal_title(row["Title"]), set()).add(
                normal_doi(row["DOI"]))
    known_records = {normal_doi(record["doi"]): record for record in records.values()
                     if record.get("doi")}
    audit = []
    new_rows = []
    for wos in wos_rows:
        limit = wos_limit(wos)
        retained = limit in {"publication year within window", "Early Access within window"}
        original, original_basis = publication_matches(wos, originals)
        queries, query_basis = publication_matches(wos, query_rows)
        candidates, basis = publication_matches(wos, base_rows)
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous candidate match for {wos['WoS ID']} ({wos['Title']})")
        selected = normal_title(wos["Title"]) in seed_titles
        database_match = bool(original or queries)
        audit.append({
            **{field: wos[field] for field in (
                "WoS ID", "Title", "DOI", "Publication Year", "Early Access Date",
                "Item Type", "Language", "Date of Export")},
            "Search limit check": limit,
            "Retained for merge": str(retained),
            "In original database exports": str(bool(original)),
            "Original export match basis": original_basis,
            "Different DOI with same title in original exports": " | ".join(sorted(
                original_dois_by_title.get(normal_title(wos["Title"]), set()) - {wos["DOI"]}
                if wos["DOI"] and not original else set())),
            "In OpenAlex 2025 search": str(any(
                row["In OpenAlex 2025 search"] == "True" for row in queries)),
            "In Scopus 2025 search": str(any(
                row["In Scopus 2025 search"] == "True" for row in queries)),
            "2025 query match basis": query_basis,
            "New to database search results": str(retained and not database_match),
            "In candidate table before WoS": str(bool(candidates)),
            "Candidate match basis": basis,
            "Already selected": str(selected),
        })
        if not retained:
            continue
        if candidates:
            row = candidates[0]
            row["Retrieval routes"] = " | ".join(sorted(set(
                row["Retrieval routes"].split(" | ") + [WOS_ROUTE])))
            if not selected and row["OpenAlex ID"] and row["PDF status"] == "not requested":
                row["Prioritised for PDF retrieval"] = "True"
                row["PDF status"] = "pending"
        else:
            new_rows.append((wos, selected, bool(original)))

    lookup_dois = {row["DOI"] for row, selected, _ in new_rows
                   if not selected and row["DOI"] and row["DOI"] not in known_records}
    for key, record in api.by_ids(lookup_dois, field="doi").items():
        doi = normal_doi(record.get("doi") or "")
        if doi in lookup_dois:
            records[key] = record
            known_records[doi] = record
    for wos, selected, original in new_rows:
        record = known_records.get(wos["DOI"])
        row = {field: wos.get(field, "") for field in fields}
        row.update({
            "OpenAlex ID": record["id"] if record else "",
            "Retrieval routes": WOS_ROUTE, "In 2018-2025 period": "True",
            "Known in original exports": str(original), "Already selected": str(selected),
            "Prioritised for PDF retrieval": str(not selected),
            "Screening status": "not reassessed" if selected else "pending",
            "PDF status": ("not requested" if selected else "pending" if record else
                           "no DOI, manual retrieval required" if not wos["DOI"] else
                           "not in OpenAlex, manual retrieval required"),
        })
        prior, _ = publication_matches(wos, previous_wos)
        if prior:
            for field in ("Screening status", "PDF status", "PDF URL", "PDF file", "PDF errors"):
                row[field] = prior[0][field]
        rows.append(row)

    retained = [row for row in audit if row["Retained for merge"] == "True"]
    summary = {
        "status": "merged, screening pending", "period": "2018-2025",
        "query": (
            'TS=("machine learning" OR "deep learning" OR "neural networks") '
            'AND TS=("seismic" OR "seismology") AND TS=("wave equation") '
            'AND TS=(modeling OR modelling OR model OR simulation) AND PY=(2018-2025)'
        ),
        "export_dates": sorted({row["Date of Export"] for row in wos_rows}),
        "search_date_note": "Workbook records the export date, not the query or search date",
        "count_exported": len(wos_rows), "count_retained": len(retained),
        "early_access_only_date_matches": sum(
            row["Search limit check"] == "Early Access within window" for row in retained),
        "matched_original_exports": sum(row["In original database exports"] == "True"
                                        for row in retained),
        "matched_2025_queries": sum(
            row["2025 query match basis"] != "" for row in retained),
        "matched_openalex_2025_query": sum(
            row["In OpenAlex 2025 search"] == "True" for row in retained),
        "matched_scopus_2025_query": sum(
            row["In Scopus 2025 search"] == "True" for row in retained),
        "matched_any_previous_database_search": sum(
            row["New to database search results"] == "False" for row in retained),
        "new_to_database_searches": sum(row["New to database search results"] == "True"
                                       for row in retained),
        "rows_added_to_candidate_table": len(new_rows),
        "already_in_selected_corpus": sum(row["Already selected"] == "True" for row in retained),
        "work_matching": "DOI, then exact normalised title if at least one DOI is missing",
    }
    return rows, audit, summary


def import_wos(wos_rows, previous_wos=()):
    candidates_file = OUTPUT / "candidates.csv"
    records_file = OUTPUT / "records.json"
    report_file = OUTPUT / "search_log.json"
    candidates = read_csv(candidates_file)
    records = {record["id"]: record for record in
               json.loads(records_file.read_text(encoding="utf-8"))}
    report = json.loads(report_file.read_text(encoding="utf-8"))
    originals = read_csv(DATA / "OpenAlex_seismic_waves_both.csv")
    originals += read_csv(DATA / "Scopus_seismic_waves_both.csv")
    overlap_file = OUTPUT / "scopus_openalex_2025_overlap.csv"
    queries = read_csv(overlap_file) if overlap_file.exists() else [{
        "Title": row["title"], "DOI": row["doi"] or "",
        "In OpenAlex 2025 search": "True", "In Scopus 2025 search": "False",
    } for row in json.loads((OUTPUT / "openalex_2025_records.json").read_text(encoding="utf-8"))]
    seeds = read_csv(LEGACY_SELECTED_DATASET)
    rows, audit, summary = merge_wos(
        wos_rows, candidates + list(previous_wos), records, originals, queries, seeds, OpenAlex(OUTPUT))
    write_csv(OUTPUT / "wos_records.csv", wos_rows, list(wos_rows[0]))
    write_csv(OUTPUT / "wos_record_audit.csv", audit, list(audit[0]))
    write_csv(candidates_file, rows, list(rows[0]))
    records_file.write_text(json.dumps(list(records.values()), ensure_ascii=False), encoding="utf-8")
    report["Web_of_Science"] = summary
    report["candidate_count_all_years"] = len(rows)
    report["pdf_priority_count"] = sum(row["Prioritised for PDF retrieval"] == "True" for row in rows)
    report["metadata_priority_rule"] = report["metadata_priority_rule"].replace(
        "2025 query hits", "Search-update query hits")
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def collect():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    api = OpenAlex(OUTPUT)
    originals = read_csv(DATA / "OpenAlex_seismic_waves_both.csv")
    originals += read_csv(DATA / "Scopus_seismic_waves_both.csv")
    seeds = read_csv(LEGACY_SELECTED_DATASET)
    records_2025 = api.works(
        "from_publication_date:2025-01-01,to_publication_date:2025-12-31,"
        "title_and_abstract.search:" + QUERY
    )
    print(f"OpenAlex 2025 query: {len(records_2025)} records", flush=True)
    (OUTPUT / "openalex_2025_records.json").write_text(
        json.dumps(records_2025, ensure_ascii=False), encoding="utf-8"
    )
    resolved, seed_rows = resolve_seeds(api, seeds, originals)
    records = {record["id"]: record for record in records_2025}
    scopus_file = OUTPUT / "scopus_2025_export.csv"
    scopus_rows = read_csv(scopus_file) if scopus_file.exists() else []
    scopus_matched, scopus_unmatched, overlap = merge_scopus(api, scopus_rows, records_2025)
    records.update(scopus_matched)
    if scopus_rows:
        write_csv(OUTPUT / "scopus_openalex_2025_overlap.csv", overlap, list(overlap[0]))
        print(f"Scopus 2025 export: {len(scopus_rows)} records, "
              f"{len(scopus_matched)} matched in OpenAlex", flush=True)
    records.update(resolved)
    edges = []
    reference_ids = set()
    for seed_id, seed in resolved.items():
        for reference in seed["referenced_works"]:
            reference_ids.add(reference)
            edges.append({"Direction": "backward", "Seed ID": seed_id,
                          "Seed title": seed["title"], "Candidate ID": reference, "Round": 1})
        citing = api.works(
            f"cites:{seed_id},from_publication_date:2018-01-01,"
            "to_publication_date:2025-12-31"
        )
        for record in citing:
            records[record["id"]] = record
            edges.append({"Direction": "forward", "Seed ID": seed_id,
                          "Seed title": seed["title"], "Candidate ID": record["id"], "Round": 1})
        print(f"Citations: {seed['title']}: "
              f"{len(seed['referenced_works'])} references, {len(citing)} citing works", flush=True)
    records.update(api.by_ids(reference_ids))
    write_csv(OUTPUT / "snowballing_round1_edges.csv", edges,
              ["Direction", "Seed ID", "Seed title", "Candidate ID", "Round"])
    (OUTPUT / "records.json").write_text(
        json.dumps(list(records.values()), ensure_ascii=False), encoding="utf-8"
    )
    found_ids = {record["id"] for record in records_2025} | set(scopus_matched)
    origins = {key: set() for key in records}
    for record in records_2025:
        origins[record["id"]].add("OpenAlex unchanged query, 2025")
    for key in scopus_matched:
        origins[key].add("Scopus unchanged query, 2025")
    for edge in edges:
        if edge["Candidate ID"] in origins:
            origins[edge["Candidate ID"]].add("snowballing round 1 " + edge["Direction"])
    known_titles = {normal_title(row["Title"]) for row in originals}
    known_dois = {normal_doi(row["DOI"]) for row in originals if row.get("DOI")}
    selected_titles = {normal_title(row["Title"]) for row in seeds}
    previous_file = OUTPUT / "candidates.csv"
    previous_rows = read_csv(previous_file) if previous_file.exists() else []
    previous = {row["OpenAlex ID"]: row for row in previous_rows}
    rows = []
    for key, record in sorted(records.items()):
        if not origins[key]:
            continue
        location = record.get("primary_location") or {}
        source = location.get("source") or {}
        title_key = normal_title(record["title"])
        doi = normal_doi(record.get("doi") or "")
        selected = title_key in selected_titles
        in_period = 2018 <= record["publication_year"] <= 2025
        priority = in_period and not selected and (key in found_ids or metadata_priority(record))
        rows.append({
            "OpenAlex ID": key, "Title": record["title"],
            "Publication Year": record["publication_year"],
            "Publication Date": record["publication_date"],
            "Author": " | ".join(author["author"]["display_name"]
                               for author in record["authorships"]),
            "DOI": doi, "Source": source.get("display_name", ""),
            "Item Type": record["type"], "Language": record.get("language") or "",
            "Abstract": abstract_text(record),
            "Retrieval routes": " | ".join(sorted(origins[key])),
            "In 2018-2025 period": str(in_period),
            "Known in original exports": str(title_key in known_titles or doi in known_dois),
            "Already selected": str(selected),
            "Prioritised for PDF retrieval": str(priority),
            "Screening status": "not reassessed" if selected else "pending",
            "PDF status": "pending" if priority else "not requested",
            "PDF URL": "", "PDF file": "", "PDF errors": "",
        })
        if key in previous and previous[key]["DOI"] == doi:
            fields = ["Screening status", "PDF status", "PDF URL", "PDF file", "PDF errors"]
            if (priority and previous[key]["PDF status"] == "not requested"
                    and previous[key]["Prioritised for PDF retrieval"] == "False"):
                fields = ["Screening status"]
            for field in fields:
                rows[-1][field] = previous[key][field]
    for row in scopus_unmatched:
        title_key = normal_title(row["Title"])
        doi = normal_doi(row["DOI"])
        selected = title_key in selected_titles
        rows.append({
            "OpenAlex ID": "", "Title": row["Title"], "Publication Year": row["Year"],
            "Publication Date": "", "Author": row["Author full names"], "DOI": doi,
            "Source": row["Source title"], "Item Type": row["Document Type"],
            "Language": row["Language of Original Document"], "Abstract": row["Abstract"],
            "Retrieval routes": "Scopus unchanged query, 2025",
            "In 2018-2025 period": "True",
            "Known in original exports": str(title_key in known_titles or doi in known_dois),
            "Already selected": str(selected),
            "Prioritised for PDF retrieval": str(not selected),
            "Screening status": "not reassessed" if selected else "pending",
            "PDF status": "not in OpenAlex, manual retrieval required",
            "PDF URL": "", "PDF file": "", "PDF errors": "",
        })
        prior, _ = publication_matches(row, [item for item in previous_rows
                                              if not item["OpenAlex ID"]])
        if len(prior) == 1:
            for field in ("Screening status", "PDF status", "PDF URL", "PDF file", "PDF errors"):
                rows[-1][field] = prior[0][field]
    write_csv(OUTPUT / "candidates.csv", rows, list(rows[0]) if rows else [])
    report = {
        "completed_at_utc": timestamp(),
        "query_unchanged": QUERY,
        "openalex_2025": {"field": "title_and_abstract.search", "count": len(records_2025),
                          "publication_start": "2025-01-01", "publication_end": "2025-12-31"},
        "Web_of_Science": {"status": "pending", "period": "2018-2025",
                           "reason": "No Web of Science Core Collection export supplied"},
        "SEG_Library": {"status": "not searched",
                        "reason": "No institutional access, and HTTP 403 security verification"},
        "Scopus_2025": {
            "status": "collected" if scopus_rows else "pending",
            "export_file": scopus_file.name if scopus_rows else "",
            "query": ("TITLE-ABS-KEY(\"machine learning\" OR \"deep learning\" OR "
                      "\"neural networks\") AND TITLE-ABS-KEY(\"seismic\" OR \"seismology\") "
                      "AND TITLE-ABS-KEY(\"wave equation\") AND TITLE-ABS-KEY(modeling OR "
                      "modelling OR model OR simulation) AND PUBYEAR = 2025, limited to "
                      "English articles, conference papers and book chapters"),
            "count": len(scopus_rows),
            "matched_in_openalex": len(scopus_matched),
            "also_in_openalex_2025_search": sum(row["In OpenAlex 2025 search"] == "True"
                                               and row["In Scopus 2025 search"] == "True"
                                               for row in overlap),
            "not_found_in_openalex": len(scopus_unmatched),
        },
        "snowballing": {"status": "first round collected, screening and further rounds pending",
                        "seed_dataset": LEGACY_SELECTED_DATASET.name,
                        "seed_count": len(seeds), "resolved_seed_count": len(resolved),
                        "unresolved_seeds": [row["Seed title"] for row in seed_rows
                                             if not row["OpenAlex ID"]],
                        "citation_edges": len(edges),
                        "references_without_metadata": sorted(reference_ids - records.keys())},
        "candidate_count_all_years": len(rows),
        "pdf_priority_count": sum(row["Prioritised for PDF retrieval"] == "True" for row in rows),
        "metadata_priority_rule": (
            "Search-update query hits or title/abstract containing a seismic/full-waveform/wavefield term "
            "and a neural/learning/PINN/differentiable/automatic differentiation/autodiff/AdjointNet term, "
            "within 2018-2025, "
            "excluding already-selected titles. This prioritises downloads, not eligibility."
        ),
        "corpus_modified": False,
    }
    (OUTPUT / "search_log.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    wos_file = OUTPUT / "wos_records.csv"
    if wos_file.exists():
        import_wos(read_csv(wos_file), (row for row in previous_rows
                                      if row["Retrieval routes"] == WOS_ROUTE))


def oa_urls(record):
    locations = [record.get("best_oa_location"), record.get("primary_location")]
    locations.extend(record.get("locations") or [])
    urls = []
    for location in locations:
        if location and location.get("is_oa") and location.get("pdf_url"):
            url = location["pdf_url"]
            if urlparse(url).hostname == "arxiv.org":
                url = url.replace("http://", "https://", 1)
            if urlparse(url).scheme in {"http", "https"} and url not in urls:
                urls.append(url)
    return urls


def fetch_pdf(url, destination):
    request = Request(url, headers={"User-Agent": "scoping-ml-wave-seismology/1.0"})
    with urlopen(request, timeout=60) as response:
        content = response.read()
    if not content.startswith(b"%PDF-"):
        raise ValueError("Response is not a PDF")
    temporary = destination.with_suffix(".part")
    temporary.write_bytes(content)
    try:
        subprocess.run(["pdfinfo", str(temporary)], check=True,
                       capture_output=True, text=True)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def download_row(row, record, pdf_dir):
    destination = pdf_dir / (record["id"].rsplit("/", 1)[-1] + ".pdf")
    if row["PDF status"] == "downloaded" and destination.exists():
        return row
    errors = []
    row["PDF status"] = "no open-access PDF URL in OpenAlex"
    for url in oa_urls(record):
        try:
            fetch_pdf(url, destination)
        except (HTTPError, URLError, TimeoutError, ValueError, subprocess.CalledProcessError) as error:
            message = str(error)
            if isinstance(error, subprocess.CalledProcessError):
                message += ": " + error.stderr.strip()
            errors.append(f"{url}: {message}")
            print(f"PDF failed: {row['Title']}: {message}", file=sys.stderr, flush=True)
            row["PDF status"] = "download failed"
        else:
            row["PDF status"] = "downloaded"
            row["PDF URL"] = url
            row["PDF file"] = str(destination.relative_to(DATA.parent))
            break
    row["PDF errors"] = " | ".join(errors)
    print(f"PDF: {row['PDF status']}: {row['Title']}", flush=True)
    return row


def download():
    records = {record["id"]: record for record in
               json.loads((OUTPUT / "records.json").read_text(encoding="utf-8"))}
    rows = read_csv(OUTPUT / "candidates.csv")
    pdf_dir = OUTPUT / "pdfs"
    pdf_dir.mkdir(exist_ok=True)
    fields = list(rows[0]) if rows else []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(download_row, dict(row), records[row["OpenAlex ID"]], pdf_dir): index
            for index, row in enumerate(rows)
            if row["Prioritised for PDF retrieval"] == "True" and row["PDF status"] == "pending"
        }
        for future in as_completed(futures):
            rows[futures[future]] = future.result()
            write_csv(OUTPUT / "candidates.csv", rows, fields)
    print(f"Downloaded PDFs: {sum(row['PDF status'] == 'downloaded' for row in rows)}", flush=True)


def verify():
    checks = []
    hashes = {}
    rows = read_csv(OUTPUT / "candidates.csv")
    for row in rows:
        if row["PDF status"] != "downloaded":
            continue
        path = DATA.parent / row["PDF file"]
        info = subprocess.run(["pdfinfo", str(path)], check=True,
                              capture_output=True, text=True).stdout
        text = subprocess.run(["pdftotext", "-f", "1", "-l", "2", str(path), "-"],
                              check=True, capture_output=True, text=True).stdout
        title_found = normal_title(row["Title"]) in normal_title(text)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checks.append({
            "OpenAlex ID": row["OpenAlex ID"], "Title": row["Title"],
            "PDF file": row["PDF file"], "PDF URL": row["PDF URL"],
            "Pages": re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE).group(1),
            "Expected title in first two pages": str(title_found),
            "Expected DOI in first two pages": str(bool(row["DOI"]) and
                                                   row["DOI"] in text.casefold()),
            "SHA256": digest, "Identical PDF already seen": hashes.get(digest, ""),
            "Identity status": "title matched, version still requires review" if title_found
                               else "manual identity check required",
        })
        hashes.setdefault(digest, row["OpenAlex ID"])
    write_csv(OUTPUT / "pdf_identity_checks.csv", checks, [
        "OpenAlex ID", "Title", "PDF file", "PDF URL", "Pages",
        "Expected title in first two pages", "Expected DOI in first two pages",
        "SHA256", "Identical PDF already seen", "Identity status",
    ])
    report_file = OUTPUT / "search_log.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["pdf_verification"] = {
        "verified_at_utc": timestamp(), "readable_files": len(checks),
        "distinct_file_hashes": len(hashes),
        "manual_title_checks": sum(check["Expected title in first two pages"] == "False"
                                   for check in checks),
        "download_failures": sum(row["PDF status"] == "download failed" for row in rows),
        "without_oa_pdf_url": sum(row["PDF status"] == "no open-access PDF URL in OpenAlex"
                                  for row in rows),
        "identity_and_version_review": "pending",
    }
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Readable PDFs: {len(checks)}, distinct file hashes: {len(hashes)}, "
          f"manual title checks: {sum(check['Expected title in first two pages'] == 'False' for check in checks)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "merge-wos", "download", "verify"])
    parser.add_argument("wos_export", type=Path, nargs="?")
    arguments = parser.parse_args()
    if (arguments.stage == "merge-wos") != (arguments.wos_export is not None):
        parser.error("merge-wos requires the path to a Web of Science .xls export")
    if arguments.stage == "collect":
        collect()
    elif arguments.stage == "merge-wos":
        import_wos(read_wos_export(arguments.wos_export))
    elif arguments.stage == "download":
        download()
    else:
        verify()
