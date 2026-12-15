"""Field normalisation: source-specific raw layouts -> one canonical schema.

Every function is total (never raises on bad input; returns "" / None for unusable
values) so one corrupt record can never stop a batch. `normalize_frame` is the batch
entry point; `normalize_record` is the single-record entry point used by the API.
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata

import jellyfish
import pandas as pd

from .nicknames import canonical_first

SUFFIXES = {"jr": "jr", "jr.": "jr", "sr": "sr", "sr.": "sr", "ii": "ii", "iii": "iii", "iv": "iv"}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
STREET_ABBR = {
    "street": "st", "st": "st", "avenue": "ave", "ave": "ave", "av": "ave", "road": "rd", "rd": "rd",
    "drive": "dr", "dr": "dr", "lane": "ln", "ln": "ln", "boulevard": "blvd", "blvd": "blvd",
    "court": "ct", "ct": "ct", "place": "pl", "pl": "pl", "circle": "cir", "cir": "cir", "way": "way",
}
UNIT_WORDS = {"apt", "unit", "ste", "suite", "#", "fl", "floor", "apartment"}
_NON_ALPHA = re.compile(r"[^a-z ]")
_WS = re.compile(r"\s+")

CANON_COLS = ["first", "middle", "last", "suffix", "dob", "gender", "phone", "street", "house_no",
              "street_name", "city", "state", "zip", "ins_raw", "ins_digits", "email",
              "first_canon", "first_sdx", "last_sdx", "first_mph", "last_mph", "last_ns",
              "dob_year", "name_key", "src", "record_date", "ins_mask_len"]


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def clean_name_token(s: str) -> str:
    s = strip_accents(s or "").lower().replace("'", "").replace("’", "")
    s = s.replace("-", " ").replace(".", " ").replace(",", " ")
    s = _NON_ALPHA.sub("", s)
    return _WS.sub(" ", s).strip()


def split_name_fields(src: int, full_name: str, first_name: str, last_name: str):
    """Return (first, middle, last, suffix) already cleaned, handling each source layout."""
    first = middle = last = suffix = ""
    full_name = (full_name or "").strip()
    if full_name:
        if "," in full_name:                      # "LAST[ SFX], FIRST [M]"
            l_part, f_part = full_name.split(",", 1)
            lt = l_part.split()
            ft = f_part.split()
        else:                                     # "First [M[.]] Last [Sfx]"
            toks = full_name.split()
            ft, lt = (toks[:1], toks[1:]) if len(toks) > 1 else (toks, [])
            if len(toks) > 2 and (len(toks[1].strip(".")) == 1):
                ft, lt = [toks[0], toks[1]], toks[2:]
        first_name_tokens, last_name_tokens = ft, lt
    else:
        first_name_tokens = (first_name or "").split()
        last_name_tokens = (last_name or "").split()
    # suffix may trail either the last name or (rarely) sit alone
    while last_name_tokens and last_name_tokens[-1].lower() in SUFFIXES and len(last_name_tokens) > 1:
        suffix = SUFFIXES[last_name_tokens[-1].lower()]
        last_name_tokens = last_name_tokens[:-1]
    if len(first_name_tokens) > 1 and len(first_name_tokens[-1].strip(".")) == 1:
        middle = clean_name_token(first_name_tokens[-1])
        first_name_tokens = first_name_tokens[:-1]
    first = clean_name_token(" ".join(first_name_tokens))
    last = clean_name_token(" ".join(last_name_tokens)).replace(" ", "")  # "de la cruz"/"delacruz"
    first = first.replace(" ", "")
    return first, middle, last, suffix


def parse_dob(raw: str, src: int):
    """Return datetime.date or None. Formats are source-specific but we also
    fall back across formats because sources are not perfectly disciplined."""
    s = (raw or "").strip()
    if not s:
        return None
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            d = dt.date.fromisoformat(s)
        elif re.fullmatch(r"\d{8}", s):
            d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:]))
        elif re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", s):
            m, dd, y = s.split("/")
            d = dt.date(int(y), int(m), int(dd))               # MM/DD/YYYY (US clinic)
        elif re.fullmatch(r"\d{1,2}-[A-Za-z]{3}-\d{4}", s):
            dd, mon, y = s.split("-")
            d = dt.date(int(y), MONTHS[mon.lower()], int(dd))
        else:
            m = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", s)
            if not m:
                return None
            d = dt.date(int(m.group(3)), MONTHS[m.group(1)[:3].lower()], int(m.group(2)))
    except (ValueError, KeyError):
        return None
    if not (1900 <= d.year <= 2026):
        return None
    return d


def norm_gender(raw: str) -> str:
    s = (raw or "").strip().lower()
    if s in ("m", "male", "1"):
        return "M"
    if s in ("f", "female", "2"):
        return "F"
    return ""


def norm_phone(raw: str) -> str:
    digits = re.sub(r"\D", "", (raw or "").split("x")[0])
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits if len(digits) in (7, 10) else ""


def norm_street(addr: str):
    """-> (house_no, street_name, normalised_street_line). Unit designators are dropped:
    they are the least stable part of an address across sources."""
    a = strip_accents(addr or "").lower().replace(".", " ").replace(",", " ")
    toks = [t for t in _WS.sub(" ", a).split(" ") if t]
    out, skip_next = [], False
    for t in toks:
        if skip_next:
            skip_next = False
            continue
        if t in UNIT_WORDS:
            skip_next = True
            continue
        if t.startswith("#"):
            continue
        out.append(STREET_ABBR.get(t, t))
    house = out[0] if out and out[0].isdigit() else ""
    name_toks = [t for t in (out[1:] if house else out) if t not in STREET_ABBR.values()]
    return house, " ".join(name_toks), " ".join(out)


def split_address_blob(blob: str):
    """Sources 2 and 4 pack 'street, city, ST 12345' in one cell."""
    parts = [p.strip() for p in (blob or "").split(",")]
    if len(parts) >= 3:
        street, city = parts[0], parts[1]
        m = re.search(r"([A-Za-z]{2})?\s*(\d{5})?\s*$", parts[-1])
        st = (m.group(1) or "") if m else ""
        zp = (m.group(2) or "") if m else ""
        if len(parts) == 4:               # source 4: street, city, state, zip
            st, zp = parts[2], parts[3]
        return street, city, st, zp
    return blob or "", "", "", ""


def norm_insurance(raw: str):
    """Visible trailing digits of a masked member number. Returns (digits, mask_len)."""
    s = (raw or "").strip()
    digits = re.sub(r"\D", "", s)
    return digits, len(digits)


def norm_email(raw: str) -> str:
    s = (raw or "").strip().lower()
    return s if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", s) else ""


def norm_zip(raw: str) -> str:
    d = re.sub(r"\D", "", raw or "")
    return d[:5] if len(d) >= 5 else ""


def _code(fn, s: str) -> str:
    try:
        return fn(s) if s else ""
    except Exception:  # jellyfish raises on odd chars
        return ""


def normalize_record(r: dict) -> dict:
    """Normalise one raw record (dict with the raw column names)."""
    src = int(r.get("source") or 0)
    first, middle, last, suffix = split_name_fields(src, r.get("full_name", ""), r.get("first_name", ""),
                                                    r.get("last_name", ""))
    dob = parse_dob(r.get("dob_raw", ""), src)
    street_raw, city_raw, state_raw, zip_raw = r.get("address_raw", ""), r.get("city", ""), r.get("state", ""), r.get("zip", "")
    if src in (2, 4) and not city_raw:
        street_raw, city_raw, state_raw, zip_raw = split_address_blob(street_raw)
    house, sname, sline = norm_street(street_raw)
    digits, mlen = norm_insurance(r.get("insurance_raw", ""))
    first_canon = canonical_first(first) if first else ""
    return {
        "first": first, "middle": middle, "last": last, "suffix": suffix,
        "dob": dob.isoformat() if dob else "", "dob_year": dob.year if dob else 0,
        "gender": norm_gender(r.get("sex_raw", "")),
        "phone": norm_phone(r.get("phone_raw", "")),
        "street": sline, "house_no": house, "street_name": sname,
        "city": clean_name_token(city_raw), "state": (state_raw or "").strip().upper()[:2],
        "zip": norm_zip(zip_raw),
        "ins_raw": r.get("insurance_raw", ""), "ins_digits": digits, "ins_mask_len": mlen,
        "email": norm_email(r.get("email", "")),
        "first_canon": first_canon,
        "first_sdx": _code(jellyfish.soundex, first), "last_sdx": _code(jellyfish.soundex, last),
        "first_mph": _code(jellyfish.metaphone, first), "last_mph": _code(jellyfish.metaphone, last),
        "last_ns": _code(jellyfish.nysiis, last),
        "name_key": f"{first} {last}".strip(),
        "src": src, "record_date": r.get("record_date", ""),
    }


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Batch normalisation. Keeps record_id as the index-aligned column."""
    recs = df.to_dict("records")
    out = [normalize_record(r) for r in recs]
    n = pd.DataFrame(out)
    n.insert(0, "record_id", df["record_id"].astype(int).values)
    if "batch" in df.columns:
        n["batch"] = df["batch"].values
    return n.reset_index(drop=True)
