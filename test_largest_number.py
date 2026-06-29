"""
Hazard tests — each one pins a single failure mode that, left unguarded, produces a
wrong or garbage answer.  Run with:  python -m unittest -v

The integration test at the bottom runs the whole pipeline on the real PDF (if it can
find it) and asserts the exact headline numbers; it skips cleanly if the file is absent.
"""
import os
import unittest
from decimal import Decimal

import largest_number as ln


class Gate1_StrictValidation(unittest.TestCase):
    def test_shadow_layer_token_rejected(self):
        # The $3.33T fabricator: a duplicate-text-layer artifact with interior parens.
        self.assertIsNone(ln.normalize_token("3(3330000))"))

    def test_fused_scientific_notation_rejected(self):
        # ".1e8" would read as 1e7 and x1e6 = 1e13 — the single biggest false-max hazard.
        self.assertIsNone(ln.normalize_token(".1e8rs"))
        self.assertIsNone(ln.normalize_token(".1e8"))

    def test_letter_digit_identifier_rejected(self):
        self.assertIsNone(ln.normalize_token("0708055F"))     # program element code
        self.assertIsNone(ln.normalize_token("Repair3,735.120"))  # number fused to a word

    def test_clean_numbers_accepted(self):
        self.assertEqual(ln.normalize_token("30,704.1"), ("30,704.1", False, False))
        self.assertEqual(ln.normalize_token("6,000,000"), ("6,000,000", False, False))

    def test_prose_dollar_with_trailing_paren_accepted(self):
        # "...between $250,000 and $6,000,000)" — the trailing ')' is sentence punctuation.
        self.assertEqual(ln.normalize_token("$6,000,000)"), ("6,000,000", False, False))

    def test_leading_dot_decimal_accepted(self):
        self.assertEqual(ln.normalize_token(".000"), (".000", False, False))
        self.assertEqual(ln.normalize_token(".8"), (".8", False, False))

    def test_accounting_negative_detected(self):
        self.assertEqual(ln.normalize_token("(46.6)"), ("46.6", True, False))
        self.assertEqual(ln.normalize_token("($346.0)"), ("346.0", True, False))

    def test_malformed_comma_group_rejected(self):
        self.assertIsNone(ln.normalize_token("1,2345"))


class Gate2_UnitClassification(unittest.TestCase):
    def test_headcount_is_count_not_money(self):
        # THE headline-saver: End Strength 35,110 under "Dollars in Millions" must NOT
        # become $35.1B (which would beat the true $30.7B answer).
        self.assertEqual(
            ln.classify_row("Civilian End Strength Civilian End Strength 33,848 34,735 35,110"),
            ln.COUNT)

    def test_receipts_are_count_not_money(self):
        self.assertEqual(ln.classify_row("Number of Receipts 1,754,801 1,712,815 1,641,568"), ln.COUNT)

    def test_revenue_is_money(self):
        self.assertEqual(ln.classify_row("Total Revenue Total Revenue 28,239.2 29,176.6 30,704.1"), ln.MONEY)

    def test_percent_row(self):
        self.assertEqual(ln.classify_row("Percent Invested 7.7% 11.3% 11.2%"), ln.RATE)


class Gate3_ScaleResolution(unittest.TestCase):
    def test_dollars_in_millions_detected(self):
        unit, mult, _ = ln.detect_scale("(Dollars in Millions) FY 2023 FY 2024 FY 2025")
        self.assertEqual((unit, mult), (ln.DOLLARS, Decimal(1_000_000)))

    def test_abbrev_dollar_scale_detected(self):
        unit, mult, _ = ln.detect_scale("Supply Undelivered Orders ($M) FY 2023")
        self.assertEqual((unit, mult), (ln.DOLLARS, Decimal(1_000_000)))

    def test_hours_scale_is_not_dollars(self):
        unit, mult, _ = ln.detect_scale("(Hours in Thousands) 24,413 25,661 23,774")
        self.assertEqual((unit, mult), (ln.HOURS, Decimal(1_000)))

    def test_list_bullets_are_not_a_scale(self):
        # "(a) (b) ... (m)" enumeration must never be read as millions/billions.
        self.assertIsNone(ln.detect_scale("(a) Aircraft Procurement (b) Missile Procurement"))

    def test_scale_only_applies_to_matching_unit(self):
        self.assertTrue(ln.scale_applies(ln.DOLLARS, ln.MONEY))   # revenue under Dollars-in-Millions
        self.assertFalse(ln.scale_applies(ln.DOLLARS, ln.COUNT))  # headcount under Dollars-in-Millions
        self.assertTrue(ln.scale_applies(ln.HOURS, ln.TIME))      # hours under Hours-in-Thousands


def _find_pdf():
    candidates = [
        os.environ.get("LARGEST_NUMBER_PDF", ""),
        "FY25_Air_Force_Working_Capital_Fund.pdf",
        os.path.expanduser("~/Downloads/FY25_Air_Force_Working_Capital_Fund.pdf"),
    ]
    return next((p for p in candidates if p and os.path.exists(p)), None)


@unittest.skipUnless(_find_pdf(), "sample PDF not found; set LARGEST_NUMBER_PDF to run")
class Integration_RealDocument(unittest.TestCase):
    def test_headline_numbers(self):
        r = ln.analyze(_find_pdf())
        self.assertEqual(r["raw_top"][0].value, Decimal(6_000_000))
        self.assertEqual(r["adjusted_top"][0].value, Decimal(30_704_100_000))
        self.assertEqual(r["adjusted_headline"].value, Decimal(30_704_100_000))
        self.assertEqual(r["flagged"], [])  # nothing implausible slipped through


class Hardening_Robustness(unittest.TestCase):
    """Regression tests for the fixes from the 50-agent adversarial audit."""

    def test_prose_does_not_arm_a_scale(self):
        self.assertIsNone(ln.detect_scale("improves lives in millions of ways"))
        self.assertIsNone(ln.detect_scale("the program reached millions of Americans"))
        self.assertIsNone(ln.detect_scale("Wisconsin grant program"))

    def test_real_scale_headers_still_detected(self):
        self.assertEqual(ln.detect_scale("(Dollars in Millions) FY 2023")[0], ln.DOLLARS)
        self.assertEqual(ln.detect_scale("( Dollars in Thousands)")[0], ln.DOLLARS)
        self.assertEqual(ln.detect_scale("COST ($ IN MILLIONS) FY 2023")[0], ln.DOLLARS)
        self.assertEqual(ln.detect_scale("(Hours in Thousands) 24,413")[0], ln.HOURS)

    def test_classifier_word_boundaries(self):
        # substring false-positives that the naive matcher used to misclassify as MONEY
        self.assertNotEqual(ln.classify_row("Costa Rica exported 3,400,000 bananas"), ln.MONEY)
        self.assertNotEqual(ln.classify_row("In order to expand we surveyed 9,000 sites"), ln.MONEY)

    def test_count_with_money_word_is_not_money(self):
        self.assertEqual(ln.classify_row("Orders Processed 9,000,000"), ln.COUNT)
        self.assertEqual(ln.classify_row("Square Feet of Maintenance Space 8,000,000"), ln.COUNT)

    def test_prose_requires_dollar_sign(self):
        self.assertEqual(ln._prose_candidates("5 million people attended", 1), [])      # not money
        self.assertTrue(ln._prose_candidates("a $9.6 billion budget", 1))               # is money

    def test_empty_document_does_not_crash(self):
        msg = ln.format_report({"raw_top": [], "adjusted_top": [], "anchor": Decimal(0),
                                "flagged": [], "rejected_big": [], "page_count": 3})
        self.assertIn("No numeric values", msg)


if __name__ == "__main__":
    unittest.main()
