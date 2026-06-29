# Largest number in a PDF

Finds two things in a PDF document:

1. **Raw maximum** — the greatest numerical value printed in the document (unit doesn't matter).
2. **Adjusted maximum** — the greatest value once the document's own natural-language scale
   guidance is applied (a `3.15` under *"(Dollars in Millions)"* is really `3,150,000`).

On the sample document (`FY25 Air Force Working Capital Fund`, 114 pages):

| Answer | Value | Where it comes from |
|---|---|---|
| **Raw** | **6,000,000** | p93, prose *"…costing between $250,000 and $6,000,000"* |
| **Adjusted** | **30,704,100,000** | p13, `Total Revenue 30,704.1` under `(Dollars in Millions)` → ×1,000,000 |

## Run it

```bash
pip install -r requirements.txt
python largest_number.py path/to/document.pdf
```

Runs in a few seconds on the 114-page sample, deterministic, no network / no external API / no LLM.
Tests: `python -m unittest -v` (set `LARGEST_NUMBER_PDF=path/to.pdf` to also run the end-to-end check).

## The core idea: an allowlist, not a denylist

The naive solution — "pull every digit run and take the max" — returns **$3.33 trillion** on this
document, and most attempts to patch it stay wrong. The reason is structural: **every
catastrophically wrong answer is the same shape — a number that isn't a real, governed value,
multiplied by a scale into the billions or trillions.** Real money in a budget book caps out in the
tens of billions, so the dangerous candidates always *look* huge.

You cannot enumerate every kind of garbage (a denylist overfits and loses on the next document).
But you *can* describe what a real value looks like. So a number is admitted to the candidate pool
only after passing three gates, **all computed before any scaling**:

```
extract → [Gate 1] strict token validation
        → [Gate 2] unit classification
        → [Gate 3] scoped scale resolution
        → reduce (max) → provenance + advisory plausibility flag
```

- **Gate 1 — strict whole-token validation.** A token counts only if the *whole* thing is a clean
  number. Anything with a letter touching a digit, interior/unbalanced parens, or a stray `e` is
  rejected — and we never scrape digits out of a malformed token. *This is what makes the raw answer
  correct.*
- **Gate 2 — unit classification.** Decide what each number *measures* from its row label
  (money / count / percent / identifier / rate / time), using generic label *families* matched on
  word boundaries with light inflection tolerance (so `Obligations` and `Obligational` both match,
  but `order` does not fire inside "in order to"). Scale guidance is unit-specific, so this is how a
  headcount in a dollars table stays a headcount.
- **Gate 3 — scoped scale resolution.** Apply a scale statement to a number only when the statement
  *governs* it — their units agree (`(Dollars in Millions)` scales money; `(Hours in Thousands)`
  scales hours) and it's the nearest declaration heading that page's table. Numbers with no
  governing statement stay raw.

**Raw needs only Gate 1; adjusted needs all three.** Failing safe (missing a real value) only
*understates* the answer — it can never fabricate a trillion.

## Raw vs. adjusted are different questions

They're answered by different gates on purpose. The raw winner is a prose dollar figure
(`$6,000,000`) that isn't even in a table; the adjusted winner is a table cell (`30,704.1`) that's
meaningless until you read its header. A single pass can't answer both.

## The famous wrong answers, and the guard that kills each

| Wrong answer | Cause | Guard |
|---|---|---|
| **$3.33 trillion** | `( 3(3330000))` — a duplicate/shadow text layer fuses overlapping digits | **Gate 1** rejects the malformed token |
| **$1.75 trillion** | `Number of Receipts 1,754,801` × millions — it's a *count* | **Gate 2** tags the row `COUNT`; **Gate 3** won't scale a count |
| **$35.1 billion** | `Civilian End Strength 35,110` under *Dollars in Millions* — a *headcount* | **Gate 2** tags it `COUNT` (it's on the answer page and would beat the real max) |

## How I know it's right

- Hand-derived the ground truth from the source first (raw `6,000,000` @ p93; adjusted
  `30,704,100,000` @ p13), then asserted the program reproduces both exactly (integration test).
- Confirmed each scary number is rejected for the *right reason* (the program prints the rejected
  big tokens and the unscaled counts in its report).
- Every reported value carries provenance (page, line, classification, the governing scale
  statement, the multiplier), so any answer can be checked against the page in ~30 seconds.
- **Adversarially stress-tested** with large agent fleets that hunted for inputs producing a wrong
  headline, then hardened the cheap, high-value failures: crash-proofing scanned/corrupt PDFs;
  word-boundary + inflection-tolerant cue matching; a scale detector that won't arm on prose; a
  prose path that requires a `$`; broadened scale-header forms (`($MM)`, `(Millions of Dollars)`);
  and a corrected, *advisory* plausibility flag (below).

## Generalization — nothing is hardcoded to this file

The rules are about token *shape*, label *families*, and declaration *scope* — there are no page
numbers or document-specific strings in the logic, and the lexicons are generic budget vocabulary.
Verified end-to-end on an unrelated synthetic *Department of Commerce* budget (different agency,
different scales, different numbers): it correctly returned the raw count and the millions-scaled
revenue, and did **not** scale the count. The deliberate failure mode on an unfamiliar document is
**"miss a real value and understate,"** never **"invent a fake trillion."**

## Known limitations — the failure envelope

This targets **native-text, US-formatted budget/financial PDFs**. When a number's unit or scale is
ambiguous it is left raw, so the failure mode is *understate*, not *fabricate*. The boundaries below
are known and deliberately not built — for a document this size, a smaller correct-and-explainable
tool beats a sprawling one:

- **Column / table geometry.** Extraction is line-level, not column-aware. Where two independent
  tables sit side by side, a label or scale from one column can bleed onto the other's numbers.
  Robustly fixing this needs word-box (`extract_words`) column clustering — the **#1 next build**.
- **Plausibility flag is advisory.** Because a magnitude test cannot reliably tell a genuine large
  value (e.g. a millions figure among thousands rows) from a fabrication, the tool always reports
  the true maximum and merely **flags** it for review when it towers >10× over the next scaled
  value. It never silently suppresses a real answer.
- **Lexicon coverage.** A money row whose label uses none of the known money words (and has no `$`)
  is left unscaled — a safe understatement. Different document families (e.g. Military Personnel
  M-1) may need lexicon additions.
- **Locale / non-ASCII formats**, **scanned PDFs** (no text layer → reports "no numbers" rather than
  crashing), and **cross-page tables** (a continuation page without its own header is left unscaled)
  are out of scope and documented.

**With more time, in priority order:** column/table-aware extraction → broader scale/locale grammar
→ an LLM *judgment* layer for genuinely ambiguous labels, behind a confidence gate and out of the
deterministic number path.

## Why no LLM in the number path

Facts need reproducibility, sub-second runs, and an audit trail a model can't give (an LLM might
round `30,704.1` to "about 30 billion" and can't be unit-tested). The right place for a model is the
fuzzy classification layer, behind a confidence gate — never the component that emits the final
number. Deterministic for facts; a model for judgment.
