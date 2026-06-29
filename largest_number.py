"""
largest_number.py — find the largest RAW and largest SCALE-ADJUSTED value in a PDF.

THE TWO QUESTIONS (from the prompt)
  1. RAW      : the greatest numerical value printed in the document (unit-agnostic).
  2. ADJUSTED : the greatest value once you apply the document's own natural-language
                scale guidance — e.g. a cell of 3.15 under "(Dollars in Millions)"
                is really 3,150,000.

THE CORE INSIGHT (why this is an ALLOWLIST, not a denylist)
  Every catastrophically-wrong answer this kind of document can produce is the same
  shape: a number that is NOT a real, governed value, multiplied by a scale into the
  billions or trillions.  The real money in a budget book caps out in the tens of
  billions.  Examples we measured in the sample document:
      * "( 3(3330000))"  -> a SHADOW / duplicate-text-layer artifact -> $3.33 TRILLION
      * "Number of Receipts 1,754,801" x millions -> $1.75 TRILLION (it's a COUNT)
      * "Civilian End Strength 35,110"  x millions -> $35.1 BILLION  (it's a HEADCOUNT)
  So instead of trying to blocklist infinite kinds of garbage, we only ADMIT a number
  to the candidate pool after it passes three gates, computed BEFORE any scaling:

      Gate 1  strict whole-token validation   -> is it even a clean number?
      Gate 2  unit classification             -> what does this number measure?
      Gate 3  scoped scale resolution         -> does a scale statement govern it,
                                                  and does that statement's unit match?

  RAW only needs Gate 1.  ADJUSTED needs all three.  Failing safe (missing a real
  value) only UNDER-states the answer; it can never fabricate a trillion.

DESIGN ENVELOPE
  This targets native-text, US-formatted budget/financial PDFs (the document family the
  prompt describes).  It is deliberately conservative: when a number's unit or scale is
  ambiguous it is left RAW rather than guessed, so the failure mode is "understate," not
  "fabricate."  Known boundaries (column geometry, locale/Unicode formats, OCR) are
  listed in the README.  No network, no external API, no LLM.  Deterministic, < 1 min.
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import List, Optional, Tuple

import pdfplumber

# pdfminer logs cosmetic warnings (e.g. "Cannot set gray non-stroke color") for some
# embedded color specs; they don't affect text extraction, so keep the output clean.
logging.getLogger("pdfminer").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Scale vocabulary.  A scale statement multiplies the values it governs.  We key OFF
# THE UNIT NOUN as well as the magnitude word, because the guidance is itself
# unit-specific: "(Dollars in Millions)" governs DOLLARS, "(Hours in Thousands)"
# governs HOURS.  That is what stops a headcount in a "Dollars in Millions" table from
# being read as 35 *billion people*.
# ---------------------------------------------------------------------------
MULTIPLIER = {"thousand": Decimal(1_000), "million": Decimal(1_000_000), "billion": Decimal(1_000_000_000)}
SUFFIX = {"k": "thousand", "m": "million", "b": "billion", "mm": "million", "bn": "billion"}

# Worded form, e.g. "(Dollars in Millions)", "$ IN MILLIONS".  "in <magnitude>" counts
# as a scale ONLY when anchored by a "(", a "$", or a unit noun right before it — so
# prose like "improves lives in millions of ways" never arms a scale.  The trailing
# lookahead rejects "in millions of <non-currency>" (a counting phrase).
_DECL_WORDED = re.compile(
    r"(?:\(\s*|(?P<dol>\$)\s*|(?P<noun>dollars?|hours?|amounts?|figures?|values?|costs?|revenues?)\s+)"
    r"in\s+(?P<mag>thousand|million|billion)s?\b"
    r"(?!\s+of\s+(?!dollar|euro|pound|yen))",
    re.IGNORECASE,
)
# Abbreviated form: "($M)", "($MM)", "($B)", "($BN)", "($K)".  The "$" is REQUIRED so we
# never mistake a bare list bullet "(a) (b) ... (m)" for "millions".
_DECL_ABBREV = re.compile(r"\(\s*\$\s*(mm|bn|[mbk])\s*\)", re.IGNORECASE)
# Magnitude word carried directly by "$" or "...of dollars": "($ Millions)",
# "(Millions of Dollars)" — common US headers that omit the word "in".
_DECL_MAGWORD = re.compile(
    r"\(\s*\$\s*(?P<a>thousand|million|billion)s?\s*\)"
    r"|\b(?P<b>thousand|million|billion)s?\s+of\s+dollars\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Strict whole-token numeric grammar (Gate 1).  A token qualifies ONLY if, after peeling
# at most one leading "$", one balanced paren pair (= accounting negative), one trailing
# "%", and trailing sentence punctuation, the CORE fully matches:
#   - a comma-grouped integer (groups of exactly 3) with optional decimal, OR
#   - a plain integer with optional decimal, OR
#   - a leading-dot decimal (".000", ".8")
# Anything with a letter touching a digit, interior/unbalanced parens, a stray "e", or a
# malformed comma group fails — which kills the shadow-layer fusion "(3(3330000))"
# ($3.33T), the fused scientific notation ".1e8" (1e13), the program code "0708055F",
# and doubled-glyph garbage like "RReevveennuuee".
# ---------------------------------------------------------------------------
STRICT_CORE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)$")


def normalize_token(tok: str) -> Optional[Tuple[str, bool, bool]]:
    """Return (core_digits, is_negative, is_percent) for a clean numeric token, else None.

    We peel wrappers but NEVER salvage digits out of a malformed token (no
    strip-all-non-digits-and-concatenate) — that discipline is what makes the RAW answer
    trustworthy.
    """
    s = tok.strip()
    if not s or not any(ch.isdigit() for ch in s):
        return None
    is_percent = False
    if s.endswith("%"):
        is_percent, s = True, s[:-1]
    if s.startswith("$"):
        s = s[1:]
    is_negative = False
    if s.startswith("(") and s.endswith(")"):  # balanced parens => accounting negative
        is_negative, s = True, s[1:-1]
        if s.startswith("$"):
            s = s[1:]
    # Drop a single layer of trailing sentence punctuation, e.g. the ")" that closes an
    # outer prose parenthetical in "...between $250,000 and $6,000,000)".
    s = s.rstrip(").,;:")
    if STRICT_CORE.match(s):
        return (s, is_negative, is_percent)
    return None


# ---------------------------------------------------------------------------
# Gate 2 — unit classification.  We decide what a number MEASURES from its row's label
# vocabulary, so the right scale statement (and only the right one) attaches to it.
# Precedence is deliberate: the "don't scale" classes win over MONEY, so a count or
# identifier is never multiplied even if its label also brushes a money word.  Lexicons
# are LABEL FAMILIES, not values from this file, so they generalize.  Cues match on word
# boundaries (so 'order' doesn't fire inside "in order to") with light inflection
# tolerance (so 'obligation' still matches "Obligations"/"Obligational").
# ---------------------------------------------------------------------------
IDENTIFIER_CUES = (
    "program element", "(pe)", " pe ", "project ", "fund ", "volume ", "chapter ",
    "appropriation:", "line item", "public law", "section ", "nsn", "eeic", "budget code",
    "contract no", "invoice", "voucher", "account no", "reference",
)
# COUNT is the load-bearing class: these are the only non-money numbers large enough to
# corrupt the headline if scaled (receipts -> $1.75T, end strength -> $35B).
COUNT_CUES = (
    "number of", "end strength", "work year", "work-year", "workyear", "fte",
    "manpower", "receipts", "issues", "requisitions", "quantity", "quantities",
    "items managed", "items", "units", "barrels", "gallons", "aircraft", "personnel",
    "sorties", "employees", "cadets", "assemblages", "installations", "locations",
    "workstations", "computers", "processed", "shipped", "square feet", "square footage",
)
RATE_CUES = ("percent", "per hour", "per barrel", "per gallon", "unit cost", "cost ratio",
             "ratio", "months of", "days of", "rate per", "/bbl", "/hr")
TIME_CUES = ("hours", "hour ")
MONEY_CUES = (
    "revenue", "cost", "sales", "price", "income", "expense", "obligation", "obligational",
    "orders", "budget", "funding", "appropriation", "collection", "disburse", "payable",
    "receivable", "cash", "outlay", "net operating", "operating result", "inventory",
    "capital", "investment", "depreciation", "surcharge", "recovery", "balance",
    "purchases", "fuel", "construction", "maintenance", "pay", "payment", "payroll",
    "compensation", "allowance", "subsistence",
)

MONEY, COUNT, PERCENT, IDENTIFIER, RATE, TIME, OTHER = (
    "MONEY", "COUNT", "PERCENT", "IDENTIFIER", "RATE", "TIME", "OTHER")


def _cue_pattern(cues: Tuple[str, ...]) -> "re.Pattern":
    """Compile cues into one alternation, adding \\b where the cue edge is a word char and
    tolerating common inflections — so 'order'->'\\borders?...', '/bbl'->'/bbl\\b'."""
    parts = []
    for c in cues:
        esc = re.escape(c)
        pre = r"\b" if c[:1].isalnum() else ""
        # tolerate plural/verb inflections on word-ending cues WITHOUT re-introducing
        # substring hits ('cost' won't match 'Costa', because 'a' is not s/es/ed/ing).
        post = r"(?:s|es|ed|ing)?\b" if c[-1:].isalnum() else ""
        parts.append(pre + esc + post)
    return re.compile("|".join(parts), re.IGNORECASE)


_IDENTIFIER_RE = _cue_pattern(IDENTIFIER_CUES)
_COUNT_RE = _cue_pattern(COUNT_CUES)
_RATE_RE = _cue_pattern(RATE_CUES)
_TIME_RE = _cue_pattern(TIME_CUES)
_MONEY_RE = _cue_pattern(MONEY_CUES)


def classify_row(line: str) -> str:
    """Classify the unit-type of the numbers on a line from its label vocabulary."""
    low = line.lower()
    if _IDENTIFIER_RE.search(low):
        return IDENTIFIER
    if _COUNT_RE.search(low):
        return COUNT
    if _RATE_RE.search(low):
        return RATE
    if _TIME_RE.search(low):
        return TIME
    if _MONEY_RE.search(low):
        return MONEY
    return OTHER


# Declaration unit classes
DOLLARS, HOURS, GENERIC = "DOLLARS", "HOURS", "GENERIC"


def detect_scale(line: str) -> Optional[Tuple[str, Decimal, str]]:
    """If the line declares a scale, return (unit_class, multiplier, matched_text)."""
    m = _DECL_ABBREV.search(line)
    if m:
        return (DOLLARS, MULTIPLIER[SUFFIX[m.group(1).lower()]], m.group(0))
    m = _DECL_MAGWORD.search(line)
    if m:
        mag = (m.group("a") or m.group("b")).lower()
        return (DOLLARS, MULTIPLIER[mag], m.group(0))
    m = _DECL_WORDED.search(line)
    if m:
        noun, dollar, mag = m.group("noun"), m.group("dol"), m.group("mag").lower()
        if noun and noun.lower().startswith("hour"):
            unit = HOURS
        elif dollar or (noun and noun.lower().startswith("dollar")):
            unit = DOLLARS
        else:
            unit = GENERIC
        return (unit, MULTIPLIER[mag], m.group(0))
    return None


def scale_applies(decl_unit: str, row_type: str) -> bool:
    """A declaration scales a number only when their units agree (the whole ballgame)."""
    if decl_unit in (DOLLARS, GENERIC):
        return row_type == MONEY          # "Dollars in Millions" governs money, never headcounts
    if decl_unit == HOURS:
        return row_type == TIME           # "Hours in Thousands" genuinely scales hours
    return False


# Inline natural-language scale in prose: "$9.6 billion", "$1,449 million", "$271.9M".
# Also "natural-language guidance", so we honor it — but we REQUIRE a leading "$" and a
# leading DIGIT (so "5 million people" / a comma-only fragment cannot become money), and
# the suffix may not run into a designator like "$200 B-2".
_PROSE_WORD = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s+(thousand|million|billion)s?\b", re.IGNORECASE)
_PROSE_SUFFIX = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s?(mm|bn|[mbk])\b(?![-\w])", re.IGNORECASE)

RAW_TAG = "raw x1"  # the only provenance string that means "not scaled"


@dataclass
class Candidate:
    value: Decimal          # signed; for ADJUSTED already scaled
    token: str              # exact text as printed
    page: int
    line: str
    row_type: str
    scaled_by: str          # provenance of the multiplier; RAW_TAG means unscaled


def _prose_candidates(line: str, page: int) -> List[Candidate]:
    out: List[Candidate] = []
    for rx, kind in ((_PROSE_WORD, "word"), (_PROSE_SUFFIX, "suffix")):
        for m in rx.finditer(line):
            num = Decimal(m.group(1).replace(",", ""))
            word = m.group(2).lower()
            mag = word if kind == "word" else SUFFIX[word]
            out.append(Candidate(num * MULTIPLIER[mag], m.group(0).strip(), page, line.strip(),
                                 MONEY, f"inline '{mag}' x{MULTIPLIER[mag]:,}"))
    return out


def analyze(pdf_path: str) -> dict:
    raw_pool: List[Candidate] = []
    adj_pool: List[Candidate] = []
    rejected_big: List[Tuple[int, str, int]] = []  # (digit_count, token, page) for the audit trail

    # Private high-precision context so results never depend on the caller's Decimal settings.
    with localcontext() as ctx, pdfplumber.open(pdf_path) as pdf:
        ctx.prec = 50
        page_count = len(pdf.pages)
        for pidx, page in enumerate(pdf.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                continue  # a single corrupt page should not abort the whole document
            current_scale: Optional[Tuple[str, Decimal, str]] = None  # reset every page (no cross-page leak)
            for line in text.splitlines():
                decl = detect_scale(line)
                # A scale governs a SHORT header line, not a long prose sentence that
                # merely mentions "in millions of dollars".
                if decl and len(line.split()) <= 12:
                    current_scale = decl
                row_type = classify_row(line)
                adj_pool.extend(_prose_candidates(line, pidx))
                for tok in line.split():
                    norm = normalize_token(tok)
                    if norm is None:
                        digits = sum(ch.isdigit() for ch in tok)
                        if digits >= 7:  # remember big-looking junk so the report can show what we caught
                            rejected_big.append((digits, tok, pidx))
                        continue
                    core, is_neg, is_pct = norm
                    value = Decimal(core.replace(",", ""))
                    signed = -value if is_neg else value

                    # RAW: the printed value, any unit (Gate 1 only).
                    raw_pool.append(Candidate(signed, tok, pidx, line.strip(), row_type, RAW_TAG))

                    # ADJUSTED: apply scale only when a statement governs THIS number.  A bare
                    # 4-digit year is never scaled (a "2025" header must not become $2B); we
                    # err toward not-scaling, which only ever understates.
                    is_year = core.isdigit() and len(core) == 4 and 1900 <= int(core) <= 2099
                    if (current_scale and not is_pct and not is_year
                            and scale_applies(current_scale[0], row_type)):
                        mult = current_scale[1]
                        adj_pool.append(Candidate(signed * mult, tok, pidx, line.strip(), row_type,
                                                  f"'{current_scale[2].strip()}' x{mult:,}"))
                    else:
                        adj_pool.append(Candidate(signed, tok, pidx, line.strip(), row_type, RAW_TAG))

    raw_top = sorted(raw_pool, key=lambda c: c.value, reverse=True)[:5]
    adj_sorted = sorted(adj_pool, key=lambda c: c.value, reverse=True)
    adj_top = adj_sorted[:5]

    # Plausibility check (ADVISORY — never suppress).  The reported ADJUSTED maximum is
    # ALWAYS the largest adjusted value; we never silently report a smaller one, because a
    # magnitude test genuinely cannot tell a real spike (or a value at a higher scale, e.g.
    # a millions figure among thousands rows) from a fabrication.  Instead we FLAG the
    # maximum for human review when it towers >10x over the next-largest scaled value
    # (leave-one-out, so the maximum itself can be flagged — an earlier max-based anchor
    # could never flag its own max).  That surfaces a count fused onto a money row or a
    # mis-scaled outlier WITHOUT ever dropping a real answer.
    adjusted_headline = adj_sorted[0] if adj_sorted else None
    scaled_desc = sorted({c.value for c in adj_pool if c.scaled_by != RAW_TAG}, reverse=True)
    anchor = scaled_desc[0] if scaled_desc else Decimal(0)

    def _outlier(c: Optional[Candidate]) -> bool:
        if c is None or c.scaled_by == RAW_TAG:
            return False
        below = [v for v in scaled_desc if v < c.value]
        return bool(below) and c.value > below[0] * 10

    flagged = [adjusted_headline] if _outlier(adjusted_headline) else []

    rejected_big.sort(reverse=True)
    return {
        "page_count": page_count,
        "raw_top": raw_top,
        "adjusted_top": adj_top,
        "adjusted_headline": adjusted_headline,
        "anchor": anchor,
        "flagged": flagged[:5],
        "rejected_big": rejected_big[:8],
    }


def _fmt(c: Candidate) -> str:
    return (f"{c.value:>22,.2f}  | p{c.page:<3} | {c.row_type:<10} | {c.scaled_by}\n"
            f"{'':>22}    token={c.token!r}  line={c.line[:70]!r}")


def format_report(r: dict) -> str:
    if not r["raw_top"]:
        return ("No numeric values were found in the document.\n"
                "It may be a scanned / image-only PDF (no text layer) — OCR would be required.")
    raw, adj = r["raw_top"][0], r["adjusted_headline"]
    lines = [
        "=" * 78,
        f"Document scanned: {r['page_count']} pages",
        "=" * 78,
        "",
        f"RAW maximum      : {raw.value:,.0f}",
        f"    page {raw.page} | {raw.row_type} | token {raw.token!r}",
        f"    line: {raw.line[:72]!r}",
        "",
        f"ADJUSTED maximum : {adj.value:,.0f}",
        f"    page {adj.page} | {adj.row_type} | {adj.scaled_by}",
        f"    line: {adj.line[:72]!r}",
        "",
        "-" * 78,
        f"Top {len(r['raw_top'])} RAW candidates:",
    ]
    lines += [_fmt(c) for c in r["raw_top"]]
    lines += ["", f"Top {len(r['adjusted_top'])} ADJUSTED candidates:"]
    lines += [_fmt(c) for c in r["adjusted_top"]]
    if r["rejected_big"]:
        lines += ["", "-" * 78, "Largest tokens REJECTED by Gate 1 (would have been false giants):"]
        lines += [f"    {tok!r}  ({d} digits, p{pg}) -> rejected: not a clean number"
                  for d, tok, pg in r["rejected_big"]]
    lines += ["", "-" * 78,
              f"Plausibility anchor (largest scaled money figure): {r['anchor']:,.0f}"]
    if r["flagged"]:
        lines += ["  REVIEW: the adjusted maximum is an OUTLIER — it towers >10x over the next",
                  "          scaled value. That can be a genuine spike OR a mis-scaled count /",
                  "          side-by-side column merge; the value is reported, not dropped — verify it:"]
        lines += [f"    {c.value:,.0f} on p{c.page} [{c.row_type}] ({c.token!r})" for c in r["flagged"]]
    else:
        lines += ["  OK: the adjusted maximum is in line with the rest of the document's figures."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Find the largest raw and scale-adjusted value in a PDF.")
    ap.add_argument("pdf", help="path to the PDF file")
    args = ap.parse_args()
    try:
        result = analyze(args.pdf)
    except FileNotFoundError:
        sys.exit(f"error: file not found: {args.pdf}")
    except (IsADirectoryError, PermissionError, OSError) as e:
        sys.exit(f"error: cannot open {args.pdf}: {e}")
    except Exception as e:  # corrupt/encrypted/non-PDF: fail with a message, not a traceback
        sys.exit(f"error: could not parse {args.pdf}: {e.__class__.__name__}: {e}")
    print(format_report(result))


if __name__ == "__main__":
    main()
