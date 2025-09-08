
import os,re,json
import polars as pl
from bs4 import BeautifulSoup
CONF={
    "manifest":"/Users/bohanhou/PycharmProjects/SENTIMENTTEST/data/edgar/manifest.parquet",
    "raw_dir":"/Users/bohanhou/PycharmProjects/SENTIMENTTEST/data/edgar/raw",
    "parsed_dir":"/Users/bohanhou/PycharmProjects/SENTIMENTTEST/data/edgar/parsed",
    "items": ["1A","7"],
    "min_len": 50,
}
# --- Regex patterns (line-anchored; tolerant to punctuation) ---
ITEM_1A = re.compile(r"(?mi)^\s*item\s*1\s*a\b[\s.:–—-]*risk\s*factors?", re.I | re.M)
ITEM_7K = re.compile(r"(?mi)^\s*item\s*7\b[\s.:–—-]*management(?:\s*[’']s)?\s*discussion", re.I | re.M)  # 10-K
ITEM_2Q = re.compile(r"(?mi)^\s*item\s*2\b[\s.:–—-]*management(?:\s*[’']s)?\s*discussion", re.I | re.M)  # 10-Q
NEXT_ITEM = re.compile(r"(?mi)^\s*item\s*\d{1,2}[a-z]?\b", re.I | re.M)

def clean(s: str) -> str:
    """Collapse whitespace and trim."""
    return re.sub(r"\s+", " ", s).strip()

def make_soup(raw: str, filename: str | None = None) -> BeautifulSoup:
    """Auto-select XML vs HTML parser to avoid XMLParsedAsHTMLWarning."""
    head = raw.lstrip()[:512].lower()
    is_xml = False
    if filename and filename.lower().endswith((".xml", ".xbrl", ".xsd", ".xhtml")):
        is_xml = True
    elif head.startswith("<?xml") or "xhtml" in head:
        is_xml = True
    return BeautifulSoup(raw, "lxml-xml" if is_xml else "lxml")

def is_toc_window(text: str, start: int) -> bool:
    """Heuristic to avoid Table of Contents matches."""
    win = text[max(0, start - 200): start + 200].lower()
    if "table of contents" in win:
        return True
    if re.search(r"\.{3,}\s*\d{1,3}\s*$", win, re.M):  # dotted leaders ... 12
        return True
    return False

def find_mda_anchor(text: str):
    """Prefer 10-K Item 7; fallback to 10-Q Item 2. Skip TOC-like hits."""
    hits = list(ITEM_7K.finditer(text)) or list(ITEM_2Q.finditer(text))
    for m in hits:
        if not is_toc_window(text, m.start()):
            return m.start()
    return None

def extract_sections(html: str, need_items: list[str], filename: str | None = None) -> dict[str, str]:
    """
    Extract Item 1A and MD&A (normalize to key '7'), slicing until next 'Item X' or EOF.
    """
    soup = make_soup(html, filename=filename)
    # Preserve line breaks for line-anchored regex; strip NBSP/zero-width spaces
    text = "\n".join(soup.get_text("\n").splitlines())
    text = re.sub(r"[\u00A0\u2000-\u200B]", " ", text)

    anchors = []
    m1a = ITEM_1A.search(text)
    if m1a and not is_toc_window(text, m1a.start()):
        anchors.append(("1A", m1a.start()))

    mda_pos = find_mda_anchor(text)
    if mda_pos is not None:
        anchors.append(("7", mda_pos))  # normalize MD&A as "7"

    if not anchors:
        return {}

    anchors.sort(key=lambda x: x[1])
    out = {}
    for i, (it, s0) in enumerate(anchors):
        m_next = NEXT_ITEM.search(text, pos=s0 + 1)
        e0 = m_next.start() if m_next else len(text)
        out[it] = clean(text[s0:e0])

    return {k: v for k, v in out.items() if k in need_items}

def paragraphs(sec_text: str, min_len: int):
    """
    Split a section into paragraphs:
    - by blank lines or double spaces after a period
    - only yield paragraphs >= min_len
    """
    parts = re.split(r"(?:\n{2,}|(?<=\.)\s{2,})", sec_text)
    for p in parts:
        p2 = clean(p)
        if len(p2) >= min_len:
            yield p2

def main():
    os.makedirs(CONF["parsed_dir"], exist_ok=True)
    man = pl.read_parquet(CONF["manifest"])

    for r in man.iter_rows(named=True):
        cik = int(r["cik"])
        acc = r["accession_number"].replace("-", "")
        in_path = os.path.join(CONF["raw_dir"], f"{cik:010d}", f"{acc}.html")
        if not os.path.exists(in_path):
            continue

        # Read raw primary document
        with open(in_path, "rb") as f:
            html = f.read().decode("utf-8", errors="ignore")

        # Extract sections
        secs = extract_sections(html, CONF["items"], filename=in_path)
        if not secs:
            continue

        # Write one paragraph per line (JSONL)
        out_dir = os.path.join(CONF["parsed_dir"], f"{cik:010d}")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{acc}.jsonl")

        with open(out_path, "w", encoding="utf-8") as fo:
            for it, txt in secs.items():
                for p in paragraphs(txt, CONF["min_len"]):
                    rec = {
                        "cik": cik,
                        "ticker": r["ticker"],
                        "accession": r["accession_number"],
                        "form": r["form"],
                        "filing_date": r["filing_date"],
                        "acceptance_datetime": r["acceptance_datetime"],
                        "section": it,  # "1A" or normalized "7"
                        "paragraph": p,
                        "char_len": len(p),
                    }
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("Done: parsed JSONL in", CONF["parsed_dir"])

if __name__ == "__main__":
    main()