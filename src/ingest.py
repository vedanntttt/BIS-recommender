"""
PDF ingestion and chunking for BIS standards.

Strategy:
  1. Try section-header detection — split on lines that START with "IS XXXX: YYYY"
  2. Fallback to inline IS identifier chunking
  3. Last resort: page-based chunking
Each chunk carries standard_id (e.g. "IS 269: 1989") as primary metadata.
This standard_id is what the eval script compares against.
"""

import pdfplumber
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from config import PDF_PATH, CHUNKS_DIR

# Matches: IS 269: 1989 | IS 2185 (Part 2): 1983 | IS 1489 (Part 1): 1991
IS_ID_RE = re.compile(
    r'IS\s+(\d+(?:\s*\(Part\s*\d+\))?(?:\s*\(Section\s*\d+\))?)\s*:\s*(\d{4})',
    re.IGNORECASE
)

# Line that contains ONLY an IS identifier (section header)
IS_HEADER_RE = re.compile(
    r'(?m)^(IS\s+\d+(?:\s*\(Part\s*\d+\))?(?:\s*\(Section\s*\d+\))?\s*:\s*\d{4})\s*$',
    re.IGNORECASE
)


def normalize_std_id(is_num_raw: str, year: str) -> str:
    """Canonical form: 'IS 269: 1989' — must match eval script expectation."""
    is_num = re.sub(r'\s+', ' ', is_num_raw).strip()
    # Ensure a space before opening paren so "1489(Part 2)" and "1489 (Part 2)" both normalize identically
    is_num = re.sub(r'(\d)\(', r'\1 (', is_num)
    # Normalize Part/Section to title case so PART 2 and Part 2 don't create duplicate chunks
    is_num = re.sub(r'\(\s*[Pp][Aa][Rr][Tt]\s*(\d+)\s*\)', lambda m: f'(Part {m.group(1)})', is_num)
    is_num = re.sub(r'\(\s*[Ss][Ee][Cc][Tt][Ii][Oo][Nn]\s*(\d+)\s*\)', lambda m: f'(Section {m.group(1)})', is_num)
    return f"IS {is_num}: {year}"


def extract_pages(pdf_path: str) -> list:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        print(f"  PDF has {len(pdf.pages)} pages")
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ''
            if text.strip():
                pages.append({'page': i + 1, 'text': text})
    return pages


# Lines that look like body text / table headers / clause numbers rather than a standard title.
# NOTE: re.IGNORECASE is intentionally omitted for the whole pattern so that ^[a-z] stays
# case-sensitive (IGNORECASE would make it match uppercase too, killing all valid ALL-CAPS titles).
# Patterns that need case-insensitivity use explicit character alternatives or (?i) inline.
_NOT_TITLE_RE = re.compile(
    r'^\d'                       # numbered clause: "1. Scope", "3.2 Compressive Strength"
    r'|^\('                      # parenthesized list item: "(ii) Not more than"
    r'|^[a-z]'                   # lowercase-start = body text continuation: "be manufactured from"
    r'|^SP\s+\d'                 # SP volume cross-reference: "SP 21 : 2005"
    r'|^[Nn]ote\b'               # footnote/note line: "Note 2 — For chemical composition"
    r'|[Ss]hall'                 # body-text imperative
    r'|—\s*$'                    # trailing em-dash — clause header fragment: "Setting Time —"
    r'|[Pp]ercent'               # body-text quantity
    r'|^TABLE\b'                 # table header
    r'|^[Tt]able\b'              # table header mixed-case
    r'|[Rr]efer\s+to\s+IS\b',   # cross-reference line: "For detailed information, refer to IS 4832"
)


def extract_title(text: str) -> str:
    """Extract IS standard title from chunk text.
    SP 21 content sections start: 'IS XXX : YYYY TITLE IN CAPS' on one line.
    """
    for line in text.split('\n')[:10]:
        line = line.strip()
        if not line:
            continue
        # SP 21 pattern: IS identifier immediately followed by the title on the same line
        m = re.match(
            r'^IS\s+\d+(?:\s*\(Part\s*\d+\))?(?:\s*\(Section\s*\d+\))?\s*:\s*\d{4}\s+(.+)',
            line, re.IGNORECASE,
        )
        if m:
            candidate = m.group(1).strip()
            # Reject footnote markers, page-number suffixes, body text, and very short strings
            if len(candidate) > 5 and not re.match(r'^[†‡*§\d]', candidate) and not _NOT_TITLE_RE.search(candidate):
                return candidate
        if re.match(r'^IS\s+\d+', line, re.IGNORECASE):
            continue
        if re.match(r'^\d+$', line):
            continue
        # Skip revision tags like "(First Revision)", "(Second Revision)", etc.
        if re.match(r'^\([^)]*[Rr]evision[^)]*\)$', line):
            continue
        if 10 < len(line) < 200 and not _NOT_TITLE_RE.search(line):
            return line
    return ''


def make_chunk(std_id: str, text: str, title: str, idx: int) -> dict:
    m = IS_ID_RE.search(std_id)
    is_number = f"IS {m.group(1).strip()}" if m else std_id
    year = m.group(2) if m else ''
    safe_id = re.sub(r'[^a-zA-Z0-9]', '_', std_id)
    return {
        'id': f"std_{safe_id}_{idx}",
        'standard_id': std_id,
        'is_number': is_number,
        'year': year,
        'title': title,
        'text': text[:8000],
        'source': 'dataset',
    }


def chunk_by_headers(full_text: str) -> list:
    """Split on lines that are purely an IS identifier. Returns [] if < 5 found."""
    matches = list(IS_HEADER_RE.finditer(full_text))
    if len(matches) < 5:
        return []

    chunks = []
    seen = set()

    for i, m in enumerate(matches):
        m2 = IS_ID_RE.search(m.group(1))
        if not m2:
            continue
        std_id = normalize_std_id(m2.group(1), m2.group(2))
        if std_id in seen:
            continue
        seen.add(std_id)

        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        section_text = full_text[start:end].strip()

        if len(section_text) < 30:
            continue

        chunks.append(make_chunk(std_id, section_text, extract_title(section_text), len(chunks)))

    return chunks


def _content_score(text: str) -> int:
    """Score how much an IS identifier occurrence looks like a content section.
    SP 21 content sections always contain a Scope clause and have the title on the IS line.
    TOC entries, footnotes, and cross-references score 0.
    """
    score = 0
    if re.search(r'\bScope\b', text[:600], re.IGNORECASE):
        score += 4
    first_line = text.split('\n')[0].strip()
    if re.match(r'^IS\s+\d+[^0-9]+\d{4}\s+[A-Z]', first_line):
        score += 2  # IS number + uppercase title on same line
    if re.search(r'\b(Specification|Requirements|Manufacture|Classification)\b', text[:400], re.IGNORECASE):
        score += 1
    return score


def chunk_by_inline_standards(full_text: str) -> list:
    """
    One chunk per unique IS standard, preferring the content-section occurrence.
    SP 21 content sections follow 'SUMMARY OF' and have Scope/Requirements.
    Falls back to longest segment if no content section is identifiable.
    """
    all_hits = [
        (normalize_std_id(m.group(1), m.group(2)), m.start())
        for m in IS_ID_RE.finditer(full_text)
    ]
    if not all_hits:
        return []

    # Segment length = distance from this hit to the next IS identifier
    next_positions = [pos for _, pos in all_hits[1:]] + [len(full_text)]
    seg_lens = [nxt - start for (_, start), nxt in zip(all_hits, next_positions)]

    # For each standard, prefer content-section occurrence; break ties by segment length
    best: dict = {}  # std_id -> (content_score, seg_len, start)
    for (std_id, start), seg_len in zip(all_hits, seg_lens):
        # Use only text belonging to THIS occurrence (up to next IS identifier)
        snippet = full_text[start:start + seg_len]
        cscore = _content_score(snippet)
        prev = best.get(std_id)
        if prev is None or (cscore, seg_len) > (prev[0], prev[1]):
            best[std_id] = (cscore, seg_len, start)

    # Sort by document position for clean boundaries
    ordered = sorted(best.items(), key=lambda x: x[1][2])

    chunks = []
    for i, (std_id, (_, _, start)) in enumerate(ordered):
        end = ordered[i + 1][1][2] if i + 1 < len(ordered) else len(full_text)
        section_text = full_text[start:end].strip()
        if len(section_text) < 100:
            continue
        chunks.append(make_chunk(std_id, section_text, extract_title(section_text), i))

    return chunks


def chunk_by_pages(pages: list) -> list:
    """Last-resort: one chunk per page, primary standard_id = first IS found on page."""
    chunks = []
    seen = set()

    for page in pages:
        text = page['text'].strip()
        if len(text) < 50:
            continue
        found_ids = [
            normalize_std_id(m.group(1), m.group(2))
            for m in IS_ID_RE.finditer(text)
        ]
        primary = next((s for s in found_ids if s not in seen), None)
        if primary is None:
            continue
        seen.add(primary)
        chunk = make_chunk(primary, text, extract_title(text), len(chunks))
        chunk['all_standards_on_page'] = found_ids
        chunks.append(chunk)

    return chunks


def _quality_check(chunks: list) -> None:
    """Warn if public test set standards are missing from indexed chunks."""
    PUBLIC_STANDARDS = [
        "IS 269: 1989", "IS 383: 1970", "IS 458: 2003",
        "IS 2185 (Part 2): 1983", "IS 459: 1992", "IS 455: 1989",
        "IS 1489 (Part 2): 1991", "IS 3466: 1988", "IS 6909: 1990",
        "IS 8042: 1989",
    ]

    def norm(s):
        return s.replace(' ', '').lower()

    indexed = {norm(c['standard_id']) for c in chunks}
    missing = [s for s in PUBLIC_STANDARDS if norm(s) not in indexed]

    if missing:
        print(f"\nWARNING: {len(missing)} public test standards NOT in chunks:")
        for s in missing:
            print(f"  - {s}")
        print("Retrieval for these queries will likely fail. Check PDF content.")
    else:
        print("\nAll 10 public test standards found in chunks. Good to go!")


def ingest() -> list:
    if not Path(PDF_PATH).exists():
        print(f"ERROR: PDF not found at {PDF_PATH}")
        return []

    print(f"Reading: {PDF_PATH}")
    pages = extract_pages(PDF_PATH)
    print(f"Pages with extractable text: {len(pages)}")

    if not pages:
        print("ERROR: No text extracted. PDF may be scanned — needs OCR (pytesseract).")
        return []

    full_text = '\n'.join(p['text'] for p in pages)
    print(f"Total characters: {len(full_text):,}")

    print("\nStrategy 1: section-header detection...")
    chunks = chunk_by_headers(full_text)
    print(f"  Result: {len(chunks)} chunks")

    if len(chunks) < 10:
        print("Strategy 2: inline IS identifier chunking...")
        chunks = chunk_by_inline_standards(full_text)
        print(f"  Result: {len(chunks)} chunks")

    if len(chunks) < 5:
        print("Strategy 3: page-based chunking (last resort)...")
        chunks = chunk_by_pages(pages)
        print(f"  Result: {len(chunks)} chunks")

    if not chunks:
        print("ERROR: Zero chunks created. Inspect the PDF manually.")
        return []

    out_dir = Path(CHUNKS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'all_chunks.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    unique_stds = len(set(c['standard_id'] for c in chunks))
    print(f"\nSaved {len(chunks)} chunks ({unique_stds} unique standards) -> {out_path}")

    print("\nSample chunks:")
    for c in chunks[:5]:
        title_preview = c['title'][:55] if c['title'] else '(no title)'
        print(f"  {c['standard_id']:<32}  {title_preview}")

    _quality_check(chunks)
    return chunks


if __name__ == '__main__':
    ingest()
