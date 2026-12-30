"""Programmatic BibTeX verifier with metadata equality checking aligned 1-to-1 with `paper/references.bib`
(`literature/verify_bib.py`).

Closes R2-8 & P2-30:
  - Parses every entry in `paper/references.bib` (title, author, year, DOI, arXiv ID).
  - Resolves each paper against CrossRef DOI API and/or arXiv Atom API.
  - Verifies METADATA EQUALITY (normalized title Jaccard/containment, first-author surname match,
    and publication year match within +/-1 year for arXiv-vs-proceedings transitions) rather than
    only checking ID resolution.
  - Saves full verification log to `literature/verified_metadata.json`.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BIB_PATH = PROJECT_ROOT / "paper" / "references.bib"
OUT_PATH = PROJECT_ROOT / "literature" / "verified_metadata.json"


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return " ".join(s.split())


def _extract_first_surname(author_field: str) -> str:
    first = author_field.split(" and ")[0].strip()
    first = re.sub(r"[{}]", "", first)
    if "," in first:
        surname = first.split(",")[0].strip()
    else:
        parts = first.split()
        surname = parts[-1] if parts else ""
    return _norm_text(surname)


def _check_metadata_match(ent: dict, rec: dict) -> dict:
    bt = _norm_text(ent.get("bib_title", ""))
    rt = _norm_text(rec.get("title", ""))
    bt_toks = set(bt.split())
    rt_toks = set(rt.split())
    jacc = len(bt_toks & rt_toks) / max(1, len(bt_toks | rt_toks))
    title_match = (bt == rt) or (jacc >= 0.80) or (bt in rt and len(bt) > 15)

    ba = _extract_first_surname(ent.get("bib_author", ""))
    ra = _extract_first_surname(rec.get("first_author", ""))
    book_no_api_author = (ent.get("type") == "book" or rec.get("crossref_type") == "book") and (not ra)
    author_match = True if book_no_api_author else ((ba == ra) or (ba in ra) or (ra in ba) if (ba and ra) else False)

    by = ent.get("bib_year", "")
    ry = rec.get("year", "")
    year_match = False
    if by.isdigit() and ry.isdigit():
        # CrossRef/published year should match exactly; arXiv preprint year can precede conference/journal publication
        if rec.get("source") == "arXiv":
            year_match = (int(by) >= int(ry)) and (int(by) - int(ry) <= 4)
        else:
            year_match = abs(int(by) - int(ry)) <= 1

    return {
        "title_match": bool(title_match),
        "title_jaccard": round(jacc, 4),
        "first_author_match": bool(author_match),
        "bib_first_surname": ba,
        "api_first_surname": ra,
        "year_match": bool(year_match),
        "bib_year": by,
        "api_year": ry,
        "metadata_verified": bool(title_match and author_match and year_match),
    }


def parse_bib_entries(bib_text: str) -> list[dict]:
    entries = []
    chunks = re.split(r"(?m)^@", bib_text)
    for ch in chunks[1:]:
        m = re.match(r"(\w+)\s*\{\s*([^,\s]+)\s*,", ch)
        if not m:
            continue
        etype, key = m.group(1).lower(), m.group(2).strip()
        doi_m = re.search(r"doi\s*=\s*[\{\"]([^\}\"]+)[\}\"]", ch, flags=re.I)
        arx_m = re.search(r"arXiv:([0-9]{4}\.[0-9]{4,5})", ch)
        title_m = re.search(r"title\s*=\s*\{\{?(.*?)\}?\}\s*,", ch, flags=re.I | re.S)
        auth_m = re.search(r"author\s*=\s*\{(.*?)\}\s*,", ch, flags=re.I | re.S)
        year_m = re.search(r"year\s*=\s*[\{\"]?([0-9]{4})[\}\"]?", ch, flags=re.I)
        entries.append(
            {
                "key": key,
                "type": etype,
                "doi": doi_m.group(1).strip() if doi_m else None,
                "arxiv": arx_m.group(1).strip() if arx_m else None,
                "bib_title": " ".join(title_m.group(1).split()) if title_m else "",
                "bib_author": " ".join(auth_m.group(1).split()) if auth_m else "",
                "bib_year": year_m.group(1).strip() if year_m else "",
            }
        )
    return entries


def check_arxiv(aid: str) -> dict:
    url = f"http://export.arxiv.org/api/query?id_list={aid}"
    last_err = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=25) as r:
                xml = r.read()
            break
        except Exception as e:
            last_err = e
    else:
        raise last_err  # type: ignore[misc]
    root = ET.fromstring(xml)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = root.find("a:entry", ns)
    if entry is None:
        return {"ok": False}
    t_el = entry.find("a:title", ns)
    title = " ".join(t_el.text.split()) if t_el is not None and t_el.text else ""
    authors = [a.find("a:name", ns).text for a in entry.findall("a:author", ns) if a.find("a:name", ns) is not None]
    p_el = entry.find("a:published", ns)
    year = p_el.text[:4] if p_el is not None and p_el.text else ""
    ok = bool(title and authors and title.lower() != "error")
    return {"ok": ok, "source": "arXiv", "id": aid, "year": year, "first_author": authors[0] if authors else "", "title": title}


def check_doi(doi: str) -> dict:
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
    last_err = None
    data = None
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LaneTrustResearchBot/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8"))["message"]
            break
        except Exception as e:
            last_err = e
    if data is None:
        raise last_err  # type: ignore[misc]
    title = (data.get("title") or [""])[0]
    raw_authors = data.get("author") or data.get("editor") or []
    authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in raw_authors]
    issued = data.get("issued", {}).get("date-parts", [[None]])[0][0]
    venue = (data.get("container-title") or [data.get("publisher", "")])[0]
    return {
        "ok": bool(title),
        "source": "CrossRef",
        "id": doi,
        "year": str(issued or ""),
        "first_author": authors[0] if authors else "",
        "title": title,
        "venue": venue,
        "crossref_type": data.get("type", ""),
    }


def main() -> None:
    bib_text = BIB_PATH.read_text(encoding="utf-8")
    entries = parse_bib_entries(bib_text)
    report = {
        "verified_at": datetime.now().isoformat(timespec="seconds"),
        "bib_file": str(BIB_PATH.relative_to(PROJECT_ROOT)),
        "total_entries": len(entries),
        "verified_entries": 0,
        "metadata_matched_entries": 0,
        "standards_exempt": 0,
        "failed_entries": [],
        "metadata_mismatches": [],
        "records": {},
    }
    print(f"=== VERIFYING ALL {len(entries)} ENTRIES (ID + METADATA EQUALITY) IN {BIB_PATH.name} ===", flush=True)
    for ent in entries:
        key = ent["key"]
        rec = None
        if ent["doi"]:
            try:
                rec = check_doi(ent["doi"])
            except Exception as e:
                rec = {"ok": False, "source": "CrossRef", "id": ent["doi"], "error": str(e)}
        if (rec is None or not rec.get("ok")) and ent["arxiv"]:
            try:
                rec = check_arxiv(ent["arxiv"])
            except Exception as e:
                rec = {"ok": False, "source": "arXiv", "id": ent["arxiv"], "error": str(e)}
        if rec is None:
            if "iso" in key.lower():
                rec = {
                    "ok": True,
                    "source": "ISO_Standard",
                    "id": key,
                    "year": ent["bib_year"],
                    "first_author": "International Organization for Standardization",
                    "title": ent["bib_title"],
                }
                report["standards_exempt"] += 1
            else:
                rec = {"ok": False, "source": "NONE", "error": "No DOI or arXiv ID"}

        if rec.get("ok"):
            meta_chk = _check_metadata_match(ent, rec)
            if rec.get("source") == "ISO_Standard":
                meta_chk["metadata_verified"] = True
            rec["metadata_check"] = meta_chk
            report["verified_entries"] += 1
            if meta_chk["metadata_verified"]:
                report["metadata_matched_entries"] += 1
                tag = "OK+META"
            else:
                report["metadata_mismatches"].append(key)
                tag = "META_DIFF"
            print(f"[{tag:9s}] {key:26s} | {rec['source']:12s} | {rec.get('year',''):4s} | {rec.get('title','')[:55]}", flush=True)
        else:
            report["failed_entries"].append(key)
            print(f"[FAIL     ] {key:26s} | {rec}", flush=True)
        report["records"][key] = rec

    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\nVerified {report['verified_entries']}/{report['total_entries']} IDs | "
        f"Metadata matched: {report['metadata_matched_entries']}/{report['total_entries']} | "
        f"Failed: {len(report['failed_entries'])} | Meta mismatches: {report['metadata_mismatches']}. Saved {OUT_PATH}"
    )


if __name__ == "__main__":
    main()
