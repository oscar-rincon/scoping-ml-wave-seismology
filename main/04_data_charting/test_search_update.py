import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from search_update import (WOS_ROUTE, OpenAlex, fetch_pdf, merge_scopus, merge_wos,
                           metadata_priority, oa_urls, publication_matches, resolve_seeds,
                           wos_limit, write_csv)


class SearchUpdateTests(unittest.TestCase):
    def test_pagination_collects_all_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            api = OpenAlex(Path(directory))
            pages = [
                {"meta": {"count": 2, "next_cursor": "next"}, "results": [{"id": "W1"}]},
                {"meta": {"count": 2, "next_cursor": None}, "results": [{"id": "W2"}]},
            ]
            with patch.object(api, "get", side_effect=pages) as get:
                self.assertEqual(api.works("publication_year:2025"), [{"id": "W1"}, {"id": "W2"}])
                self.assertEqual(get.call_args_list[1].args[1]["page"], 2)

    def test_incomplete_pagination_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            api = OpenAlex(Path(directory))
            pages = [
                {"meta": {"count": 2}, "results": [{"id": "W1"}]},
                {"meta": {"count": 2}, "results": []},
            ]
            with patch.object(api, "get", side_effect=pages):
                with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                    api.works("publication_year:2025")

    def test_html_response_is_not_saved_as_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "W1.pdf"
            with patch("search_update.urlopen") as response:
                response.return_value.__enter__.return_value.read.return_value = b"<html>login</html>"
                with self.assertRaisesRegex(ValueError, "not a PDF"):
                    fetch_pdf("https://example.org/article", destination)
            self.assertFalse(destination.exists())

    def test_pdf_urls_must_be_open_access(self):
        record = {
            "primary_location": {"is_oa": False, "pdf_url": "https://example.org/paywalled.pdf"},
            "best_oa_location": {"is_oa": True, "pdf_url": "https://example.org/open.pdf"},
            "locations": [{"is_oa": True, "pdf_url": "https://example.org/open.pdf"}],
        }
        self.assertEqual(oa_urls(record), ["https://example.org/open.pdf"])

    def test_priority_does_not_require_original_query_terms(self):
        self.assertTrue(metadata_priority({
            "title": "Seismic inversion with automatic differentiation",
            "abstract_inverted_index": None,
        }))
        self.assertFalse(metadata_priority({
            "title": "Neural networks for image classification",
            "abstract_inverted_index": None,
        }))

    def test_related_journal_seed_preserves_charted_preprint_year(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_csv(output / "seed_identifier_checks.csv", [{
                "Seed title": "A study", "Related DOI": "10.1234/journal",
                "Evidence URL": "https://arxiv.org/abs/1234.56789",
            }], ["Seed title", "Related DOI", "Evidence URL"])
            api = Mock()
            api.by_ids.return_value = {"W1": {
                "id": "W1", "doi": "https://doi.org/10.1234/journal",
                "title": "A study", "publication_year": 2024,
            }}
            with patch("search_update.OUTPUT", output):
                resolved, rows = resolve_seeds(api, [{
                    "Title": "A study", "Publication Year": "2023",
                }], [{"Title": "A study", "DOI": "10.1234/preprint"}])
            self.assertEqual(list(resolved), ["W1"])
            self.assertEqual(rows[0]["Charted year"], "2023")
            self.assertEqual(rows[0]["Retrieved year"], 2024)
            self.assertEqual(rows[0]["Resolution evidence"], "https://arxiv.org/abs/1234.56789")
            api.works.assert_not_called()

    def test_ambiguous_title_is_left_unresolved(self):
        with tempfile.TemporaryDirectory() as directory:
            api = Mock()
            api.by_ids.return_value = {}
            api.works.return_value = [
                {"id": "W1", "title": "A study"},
                {"id": "W2", "title": "A study"},
            ]
            with patch("search_update.OUTPUT", Path(directory)):
                resolved, rows = resolve_seeds(api, [{
                    "Title": "A study", "Publication Year": "2023",
                }], [])
            self.assertEqual(resolved, {})
            self.assertEqual(rows[0]["Resolution status"], "unresolved_requires_manual_check")

    def test_scopus_records_are_matched_by_doi_then_title(self):
        api = Mock()
        api.by_ids.return_value = {"W1": {"id": "W1", "doi": "https://doi.org/10.1/a",
                                          "title": "Alpha"}}
        openalex = [{"id": "W1", "doi": "https://doi.org/10.1/a", "title": "Alpha"},
                    {"id": "W2", "doi": None, "title": "Beta study"},
                    {"id": "W3", "doi": None, "title": "Only OpenAlex"}]
        scopus = [
            {"Title": "Alpha", "DOI": "10.1/A", "EID": "e1", "Document Type": "Article"},
            {"Title": "Beta Study", "DOI": "10.1/b", "EID": "e2", "Document Type": "Article"},
            {"Title": "Only Scopus", "DOI": "10.1/c", "EID": "e3", "Document Type": "Article"},
        ]
        matched, unmatched, overlap = merge_scopus(api, scopus, openalex)
        self.assertEqual(set(matched), {"W1", "W2"})
        self.assertEqual([row["EID"] for row in unmatched], ["e3"])
        self.assertEqual([row["Match basis"] for row in overlap[:3]],
                         ["DOI", "exact title", "not found in OpenAlex"])
        self.assertEqual(overlap[3]["OpenAlex ID"], "W3")
        self.assertEqual(overlap[3]["In Scopus 2025 search"], "False")

    def test_wos_limits_use_early_access_without_overwriting_final_year(self):
        row = {"Language": "English", "Item Type": "Article; Early Access",
               "Publication Year": "2026", "Early Access Date": "SEP 2025"}
        self.assertEqual(wos_limit(row), "Early Access within window")
        self.assertEqual(wos_limit(dict(row, **{"Early Access Date": "JAN 2026"})),
                         "outside publication window")
        self.assertEqual(wos_limit(dict(row, **{"Item Type": "Review"})),
                         "document type outside search limits")

    def test_exact_title_does_not_merge_different_dois(self):
        row = {"DOI": "10.1/journal", "Title": "A study"}
        preprint = {"DOI": "10.1/preprint", "Title": "A study"}
        without_doi = {"DOI": "", "Title": "A Study"}
        self.assertEqual(publication_matches(row, [preprint]), ([], ""))
        self.assertEqual(publication_matches(row, [preprint, without_doi]),
                         ([without_doi], "exact normalised title"))

    def test_wos_merge_preserves_candidate_state_and_is_idempotent(self):
        api = Mock()
        api.by_ids.return_value = {}
        previous = [{
            "OpenAlex ID": "W1", "Title": "Matched", "DOI": "10.1/matched",
            "Retrieval routes": "snowballing round 1 forward", "PDF status": "downloaded",
            "PDF URL": "https://example.org/open.pdf", "PDF file": "pdfs/W1.pdf",
            "PDF errors": "", "Prioritised for PDF retrieval": "True",
            "Screening status": "full text pending", "Publication Year": "2025",
            "In 2018-2025 period": "True", "Known in original exports": "False",
            "Already selected": "False",
        }]
        base = {"Language": "English", "Item Type": "Article", "Publication Year": "2026",
                "Early Access Date": "DEC 2025", "Date of Export": "2026-12-06"}
        wos = [dict(base, **{"WoS ID": "w1", "Title": "Matched", "DOI": "10.1/matched"}),
               dict(base, **{"WoS ID": "w2", "Title": "New", "DOI": ""})]
        rows, audit, summary = merge_wos(wos, previous, {}, [], [], [], api)
        self.assertEqual(summary["rows_added_to_candidate_table"], 1)
        self.assertEqual(summary["new_to_database_searches"], 2)
        self.assertIn(WOS_ROUTE, rows[0]["Retrieval routes"])
        self.assertEqual(rows[0]["PDF file"], "pdfs/W1.pdf")
        self.assertEqual(rows[0]["Screening status"], "full text pending")
        self.assertEqual(rows[1]["PDF status"], "no DOI, manual retrieval required")
        self.assertEqual(rows[1]["Publication Year"], "2026")
        self.assertEqual(merge_wos(wos, rows, {}, [], [], [], api), (rows, audit, summary))


if __name__ == "__main__":
    unittest.main()
