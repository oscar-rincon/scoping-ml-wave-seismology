import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review_update as update
from search_update import read_csv


class ReviewUpdateTests(unittest.TestCase):
    def test_distinct_dois_are_not_merged_by_title(self):
        rows = [
            {"Title": "A seismic model", "DOI": "10.1/preprint"},
            {"Title": "A SEISMIC model", "DOI": "10.1/journal"},
            {"Title": "A seismic model", "DOI": ""},
        ]
        self.assertEqual(update.assign_record_keys(rows),
                         ["doi:10.1/preprint", "doi:10.1/journal", "title:aseismicmodel"])

    def test_limits_keep_proceedings_and_early_access_but_not_reviews(self):
        row = {"Publication Year": "2025", "Language": "English",
               "Item Type": "Conference paper"}
        self.assertEqual(update.filter_reason(row), "")
        row.update({"Publication Year": "2026", "Item Type": "Article; Early Access",
                    "Early Access Date": "NOV 2025"})
        self.assertEqual(update.filter_reason(row), "")
        row["Item Type"] = "Review"
        self.assertEqual(update.filter_reason(row), "document type outside limits")

    def test_audit_writes_heterogeneous_export_rows_and_reconciles_venn(self):
        base = {"Title": "Model", "DOI": "10.1/model", "Publication Year": "2025",
                "Item Type": "article", "Language": "en", "Author": "Author",
                "Source": "Journal", "Search batch": "export", "Early Access Date": ""}
        raw = [
            {**base, "Database": "OpenAlex", "Record ID": "old", "Publication Year": "2017"},
            {**base, "Database": "Scopus", "Record ID": "retained"},
            {**base, "Database": "Web of Science", "Record ID": "wos", "WoS ID": "wos"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "search_log.json").write_text(json.dumps(
                {"snowballing": {"references_without_metadata": []}}))
            with patch.object(update, "OUTPUT", output), \
                    patch.object(update, "source_rows", return_value=raw), \
                    patch.object(update, "read_csv", return_value=[]):
                sets, registry, counts = update.audit_search()
            audit = read_csv(output / "database_record_audit.csv")
            self.assertEqual(len(audit), 3)
            self.assertEqual(audit[0]["WoS ID"], "")
            self.assertEqual(audit[0]["Record key"], "")
            self.assertEqual(counts["database_union"], 1)
            self.assertEqual(sum(counts["database_venn"].values()), 1)
            self.assertEqual(len(registry), len(set.union(*sets.values())))

    def test_title_only_publication_versions_require_confirmation(self):
        base = {"Title": "A seismic model", "Decision": "eligible",
                "Item Type": "journalArticle", "Publication Year": "2025"}
        rows = [
            {**base, "Record ID": "one", "DOI": "10.1/one"},
            {**base, "Record ID": "two", "DOI": "10.1/two"},
        ]
        with self.assertRaisesRegex(ValueError, "identity verification"):
            update.provisional_studies(rows)
        for row in rows:
            row["Version group"] = "verified-model"
        included, versions = update.provisional_studies(rows)
        self.assertEqual(len(included), 1)
        self.assertEqual(len(versions), 1)
        self.assertEqual(versions[0]["Match basis"], "confirmed publication-version group")

    def test_same_doi_with_revised_title_counts_once(self):
        base = {"Decision": "eligible", "Item Type": "journalArticle",
                "Publication Year": "2025", "DOI": "10.1/model"}
        rows = [{**base, "Title": "Original title", "Record ID": "one"},
                {**base, "Title": "Revised title", "Record ID": "two"}]
        included, versions = update.provisional_studies(rows)
        self.assertEqual(len(included), 1)
        self.assertEqual(versions[0]["Match basis"], "same DOI")

    def test_dimension_order_does_not_split_the_same_category(self):
        self.assertEqual(update.compact_dimension("2D and 1D"),
                         update.compact_dimension("1D / 2D"))


if __name__ == "__main__":
    unittest.main()
