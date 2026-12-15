"""Synthetic multi-source patient generator (seeded, deterministic, no real data).

Writes (all under data/):
  records/all_records.csv   raw, source-formatted records (NO entity ids)
  truth/truth_all.csv       record_id -> entity_id (+ household / lookalike flags)

Run:  python scripts/generate_data.py [--seed 42] [--people 66000]
The split into train / dev / sealed test is done by scripts/split_data.py.

Realism choices (each is documented in DATA.md):
  * people live in households; household members share surname, address, usually
    a landline and an insurance policy number (differing only in a 2-digit
    dependent code)  -> "family members at one address"
  * twins (same DOB, surname, address, similar first name), and Jr/Sr pairs
  * names are Zipf-distributed, so unrelated people collide on name
  * five sources, each with its own field layout, date/phone/address format,
    insurance-number masking length and error profile
  * noise: typos, nicknames, swapped name parts, swapped DD/MM, missing fields,
    old addresses/phones (driven by record date), married-name changes,
    persistent mis-spellings (the same wrong spelling recurs for a person)
  * source 5 (portal; has an extra `email` field) and a "late" batch
    (record_date >= 2026-10-01, any source) are tagged in column `batch`
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

from faker import Faker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm.nicknames import NICKNAMES  # noqa: E402

LATE_START = dt.date(2026, 10, 1)
LATE_END = dt.date(2026, 12, 10)
BASE_START = dt.date(2019, 1, 1)
BASE_END = dt.date(2026, 9, 30)
REF_DATE = dt.date(2026, 12, 15)

QUALITY = {1: 0.6, 2: 1.0, 3: 0.8, 4: 1.5, 5: 1.3}          # error multiplier per source
PHONE_MISSING = {1: 0.25, 2: 0.20, 3: 0.55, 4: 0.15, 5: 0.08}
ADDR_MISSING = {1: 0.08, 2: 0.10, 3: 0.20, 4: 0.28, 5: 0.05}
INS_MISSING = {1: 0.35, 2: 0.45, 3: 0.50, 4: 0.30, 5: 0.50}
INS_SHOWN = {1: 6, 2: 4, 3: 5, 4: 6, 5: 4}                   # trailing digits visible
SOURCE_W = {1: 0.30, 2: 0.25, 3: 0.25, 4: 0.20}

KEYBOARD = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok",
    "o": "ipl", "p": "ol", "a": "qsz", "s": "awdx", "d": "sefc", "f": "drgv", "g": "fthb",
    "h": "gyjn", "j": "hukm", "k": "jil", "l": "kop", "z": "asx", "x": "zsc", "c": "xdv",
    "v": "cfb", "b": "vgn", "n": "bhm", "m": "nj",
}
PHONETIC_SWAPS = [("ph", "f"), ("f", "ph"), ("ck", "k"), ("k", "c"), ("c", "k"), ("y", "i"),
                  ("i", "y"), ("ee", "ea"), ("ea", "ee"), ("ie", "y"), ("ou", "ow"), ("s", "z"),
                  ("z", "s"), ("th", "t"), ("ll", "l"), ("tt", "t"), ("nn", "n"), ("mm", "m")]
STREET_TYPES = [("Street", "St"), ("Avenue", "Ave"), ("Road", "Rd"), ("Drive", "Dr"),
                ("Lane", "Ln"), ("Boulevard", "Blvd"), ("Court", "Ct"), ("Place", "Pl"),
                ("Way", "Way"), ("Circle", "Cir")]
EXTRA_SURNAMES = ["O'Connor", "O'Brien", "De La Cruz", "Van Der Berg", "McDonald", "MacLeod",
                  "St. Claire", "Al-Hassan", "Nguyen", "Patel", "Singh", "Kumar", "Sharma", "Reddy",
                  "Iyer", "Nair", "Gupta", "Khan", "Chen", "Wang", "Kim", "Park", "Garcia", "Martinez"]
EMAIL_DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com", "proton.me"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_FULL = ["January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December"]


# ----------------------------------------------------------------------------- model
@dataclass
class Address:
    number: int
    street: str          # e.g. "Maple"
    stype: int           # index into STREET_TYPES
    unit: str            # "" or "Apt 4B"
    city: str
    state: str
    zip: str


@dataclass
class Person:
    pid: int
    household: int
    gender: str                       # M / F
    first: str
    middle: str                       # "" or initial letter
    last_hist: list                   # [(from_date, last)]
    dob: dt.date
    suffix: str = ""
    policy: str = ""                  # 8 digits (shared in household)
    dep: str = ""                     # 2 digits
    has_insurance: bool = True
    mobile_hist: list = field(default_factory=list)   # [(from_date, phone)]
    landline_hist: list = field(default_factory=list) # shared household list
    addr_hist: list = field(default_factory=list)     # shared household list
    email: str = ""
    pref_nick: str = ""               # persistent nickname
    alias_last: str = ""              # persistent mis-spelling of last name
    alias_first: str = ""
    flags: set = field(default_factory=set)           # twin / jr_sr / married / moved
    policy_hist: list = field(default_factory=list)   # [(from_date, policy, dep)] job/insurer change


# ----------------------------------------------------------------------------- helpers
class Gen:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        Faker.seed(seed)
        self.fk = Faker("en_US")
        self._build_pools()
        self.next_phone = 2_000_000
        self.used_policy: set[str] = set()

    def _build_pools(self):
        fk, rng = self.fk, self.rng
        male, female = set(), set()
        for _ in range(12000):
            male.add(fk.first_name_male())
            female.add(fk.first_name_female())
        male, female = sorted(male), sorted(female)
        last = set()
        for _ in range(12000):
            last.add(fk.last_name())
        last = sorted(last) + EXTRA_SURNAMES
        # nickname-bearing names go first so they are the most common (as in real life)
        def order(pool):
            nick = [n for n in pool if n.lower() in NICKNAMES]
            rest = [n for n in pool if n.lower() not in NICKNAMES]
            rng.shuffle(nick)
            rng.shuffle(rest)
            return nick + rest
        self.male = order(male)
        self.female = order(female)
        rng.shuffle(last)
        self.last = last
        self.w_male = [1.0 / (i + 8) ** 0.85 for i in range(len(self.male))]
        self.w_female = [1.0 / (i + 8) ** 0.85 for i in range(len(self.female))]
        self.w_last = [1.0 / (i + 6) ** 0.8 for i in range(len(self.last))]
        streets = set()
        for _ in range(4000):
            streets.add(fk.street_name().rsplit(" ", 1)[0])
        self.streets = sorted(streets)
        cities = {}
        for _ in range(500):
            c = fk.city()
            cities[c] = (c, fk.state_abbr(), fk.postcode())
        self.cities = sorted(cities.values())

    def pick_first(self, gender):
        if gender == "M":
            return self.rng.choices(self.male, self.w_male)[0]
        return self.rng.choices(self.female, self.w_female)[0]

    def pick_last(self):
        return self.rng.choices(self.last, self.w_last)[0]

    def new_address(self) -> Address:
        rng = self.rng
        city, state, zp = rng.choice(self.cities)
        # vary the last 2 zip digits so zip is not a perfect city key
        zp = zp[:3] + f"{rng.randint(0, 99):02d}"
        unit = (rng.choice(["Apt ", "Unit ", "#"]) + str(rng.randint(1, 40))) if rng.random() < 0.18 else ""
        return Address(rng.randint(1, 9899), rng.choice(self.streets), rng.randrange(len(STREET_TYPES)),
                       unit, city, state, zp)

    def new_phone(self) -> str:
        rng = self.rng
        return f"{rng.choice([201, 212, 303, 310, 404, 415, 512, 602, 617, 704, 713, 808, 919]):d}" \
               f"{rng.randint(2, 9)}{rng.randint(0, 9)}{rng.randint(0, 9)}{rng.randint(0, 9999):04d}"[:10]

    def new_policy(self) -> str:
        while True:
            p = f"{self.rng.randint(10_000_000, 99_999_999)}"
            if p not in self.used_policy:
                self.used_policy.add(p)
                return p

    def rand_date(self, a: dt.date, b: dt.date) -> dt.date:
        return a + dt.timedelta(days=self.rng.randint(0, (b - a).days))


def dob_for_age(g: Gen, age: float) -> dt.date:
    days = int(age * 365.25) + g.rng.randint(0, 364)
    return REF_DATE - dt.timedelta(days=max(days, 1))


# ----------------------------------------------------------------------------- population
def build_population(g: Gen, n_people: int) -> list[Person]:
    rng = g.rng
    people: list[Person] = []
    hh_id = 0
    _ctr = [10_000_000]

    def hh_id_next():
        _ctr[0] += 1
        return _ctr[0]

    while len(people) < n_people:
        hh_id += 1
        size = rng.choices([1, 2, 3, 4, 5], [0.45, 0.22, 0.15, 0.12, 0.06])[0]
        last = g.pick_last()
        # household address history (+ landline history); some households move late 2026
        a0 = g.new_address()
        addr_hist = [(dt.date(2000, 1, 1), a0)]
        land_hist = [(dt.date(2000, 1, 1), g.new_phone())]
        if rng.random() < 0.45:                          # moved once in the window
            d = g.rand_date(dt.date(2019, 6, 1), dt.date(2026, 6, 1))
            addr_hist.append((d, g.new_address()))
            if rng.random() < 0.7:
                land_hist.append((d, g.new_phone()))
            if rng.random() < 0.10:                      # moved twice
                d2 = d + dt.timedelta(days=rng.randint(200, 700))
                if d2 < BASE_END:
                    addr_hist.append((d2, g.new_address()))
        if rng.random() < 0.06:                          # moved during the late batch window
            d = g.rand_date(dt.date(2026, 8, 1), dt.date(2026, 11, 15))
            addr_hist.append((d, g.new_address()))
            land_hist.append((d, g.new_phone()))
        policy = g.new_policy()
        dep_n = 0

        members: list[Person] = []

        def make(gender, first, dob, lastname, extra_flags=(), suffix=""):
            nonlocal dep_n
            dep_n += 1
            p = Person(pid=len(people) + len(members), household=hh_id, gender=gender, first=first,
                       middle=rng.choice("ABCDEFGHJKLMNPRSTW") if rng.random() < 0.45 else "",
                       last_hist=[(dt.date(1900, 1, 1), lastname)], dob=dob, suffix=suffix,
                       policy=policy, dep=f"{dep_n:02d}", has_insurance=rng.random() < 0.82,
                       landline_hist=land_hist, addr_hist=addr_hist)
            p.flags.update(extra_flags)
            if rng.random() < 0.22 and p.first.lower() in NICKNAMES:
                p.pref_nick = rng.choice(NICKNAMES[p.first.lower()])
            if rng.random() < 0.03:
                p.alias_last = mutate_name(rng, lastname, force=True)
            if rng.random() < 0.015:
                p.alias_first = mutate_name(rng, first, force=True)
            if age_of(dob) >= 16 and rng.random() < 0.65:
                p.mobile_hist = [(dt.date(2000, 1, 1), g.new_phone())]
                if rng.random() < 0.25:
                    p.mobile_hist.append((g.rand_date(dt.date(2020, 1, 1), dt.date(2026, 8, 1)), g.new_phone()))
            if len(addr_hist) > 1:
                p.flags.add("moved")
            if rng.random() < 0.55:
                nm = (p.pref_nick or p.first).lower()
                sep = rng.choice([".", "_", ""])
                p.email = f"{nm}{sep}{lastname.lower().replace(' ', '').replace(chr(39), '')}" \
                          f"{rng.choice(['', str(dob.year), str(rng.randint(1, 99))])}@{rng.choice(EMAIL_DOMAINS)}"
            return p

        a_gender = rng.choice("MF")
        a_age = rng.choices([rng.uniform(18, 35), rng.uniform(35, 60), rng.uniform(60, 92)], [0.3, 0.45, 0.25])[0]
        adult1_first = g.pick_first(a_gender)
        adult1 = make(a_gender, adult1_first, dob_for_age(g, a_age), last)
        members.append(adult1)
        if size >= 2:
            sp_gender = ("F" if a_gender == "M" else "M") if rng.random() < 0.92 else a_gender
            sp_last = last if rng.random() < 0.55 else g.pick_last()
            sp = make(sp_gender, g.pick_first(sp_gender), dob_for_age(g, max(18, a_age + rng.uniform(-6, 6))), sp_last)
            # married-name change: female spouse whose records may carry either surname
            if sp_gender == "F" and sp_last == last and rng.random() < 0.35:
                maiden = g.pick_last()
                when = g.rand_date(dt.date(2019, 6, 1), dt.date(2026, 3, 1))
                sp.last_hist = [(dt.date(1900, 1, 1), maiden), (when, last)]
                sp.flags.add("married_name")
            members.append(sp)
        n_kids = size - len(members)
        kid_ages = []
        for _ in range(n_kids):
            age = a_age - rng.uniform(20, 40)
            if age < 0:
                age = rng.uniform(0.2, 15)
            kid_ages.append(age)
        for age in kid_ages:
            kg = rng.choice("MF")
            first = g.pick_first(kg)
            flags, suffix = (), ""
            if a_gender == "M" and kg == "M" and age > 0.5 and rng.random() < 0.12:
                first, suffix = adult1.first, "Jr"          # Jr/Sr lookalike
                flags = ("jr_sr",)
                adult1.flags.add("jr_sr")
                if rng.random() < 0.3:
                    adult1.suffix = "Sr"
            kid = make(kg, first, dob_for_age(g, age), last, flags, suffix)
            members.append(kid)
            if rng.random() < 0.05:                           # twin
                tg = kg if rng.random() < 0.5 else ("F" if kg == "M" else "M")
                if tg == kg and rng.random() < 0.6:
                    cand = [n for n in (g.male if tg == "M" else g.female) if n[0] == first[0] and n != first]
                    tfirst = rng.choice(cand[:80]) if cand else g.pick_first(tg)
                else:
                    tfirst = g.pick_first(tg)
                twin = make(tg, tfirst, kid.dob, last, ("twin",))
                kid.flags.add("twin")
                members.append(twin)
        # grown household members sometimes live elsewhere (own address, own phone)
        for m in members[1:]:
            if age_of(m.dob) >= 19 and rng.random() < 0.30:
                when = g.rand_date(dt.date(2019, 1, 1), dt.date(2026, 6, 1))
                m.addr_hist = [(dt.date(2000, 1, 1), addr_hist[0][1]), (when, g.new_address())]
                m.mobile_hist = m.mobile_hist or [(dt.date(2000, 1, 1), g.new_phone())]
                m.landline_hist = [(dt.date(2000, 1, 1), g.new_phone())]
                m.flags.add("moved_out")
        for m in members:
            if age_of(m.dob) >= 20 and rng.random() < 0.10:      # identity drift cohort
                when = g.rand_date(dt.date(2021, 1, 1), dt.date(2026, 5, 1))
                m.last_hist.append((when, g.pick_last()))
                m.addr_hist = list(m.addr_hist) + [(when, g.new_address())]
                m.landline_hist = list(m.landline_hist) + [(when, g.new_phone())]
                m.mobile_hist = [(dt.date(2000, 1, 1), g.new_phone()), (when, g.new_phone())]
                m.policy_hist = [(when, g.new_policy(), "01")]
                m.flags.add("drift")
            elif rng.random() < 0.18:
                m.policy_hist = [(g.rand_date(dt.date(2020, 1, 1), dt.date(2026, 6, 1)), g.new_policy(), "01")]
        for m in members:
            if rng.random() < 0.06:
                m.flags.add("messy")
        people.extend(members)
        # namesakes: an unrelated person sharing first+last name and a nearby birth date
        for m in list(members):
            if rng.random() < 0.035:
                ns_dob = m.dob + dt.timedelta(days=rng.randint(-900, 900)) if rng.random() > 0.08 else m.dob
                ns = Person(pid=len(people), household=hh_id_next(), gender=m.gender, first=m.first, middle="",
                            last_hist=[(dt.date(1900, 1, 1), m.last_hist[-1][1])], dob=ns_dob,
                            policy=g.new_policy(), dep="01", has_insurance=rng.random() < 0.82)
                a = g.new_address()
                if rng.random() < 0.4:
                    a.city, a.state = m.addr_hist[0][1].city, m.addr_hist[0][1].state
                ns.addr_hist = [(dt.date(2000, 1, 1), a)]
                ns.landline_hist = [(dt.date(2000, 1, 1), g.new_phone())]
                if rng.random() < 0.6:
                    ns.mobile_hist = [(dt.date(2000, 1, 1), g.new_phone())]
                ns.flags.add("namesake")
                m.flags.add("namesake")
                people.append(ns)
    return people


def age_of(d: dt.date) -> float:
    return (REF_DATE - d).days / 365.25


# ----------------------------------------------------------------------------- noise
def mutate_name(rng: random.Random, s: str, force: bool = False) -> str:
    """One random edit; letters only, keeps first letter most of the time."""
    if len(s) < 3:
        return s
    op = rng.choice(["sub", "del", "ins", "swap", "dbl", "phon", "kb", "kb"])
    chars = list(s)
    i = rng.randrange(1 if rng.random() < 0.8 else 0, len(chars))
    low = s.lower()
    if op == "phon":
        cand = [(a, b) for a, b in PHONETIC_SWAPS if a in low]
        if cand:
            a, b = rng.choice(cand)
            j = low.index(a)
            return (s[:j] + (b.capitalize() if s[j].isupper() and j == 0 else b) + s[j + len(a):])
        op = "sub"
    if op == "kb" or op == "sub":
        c = chars[i].lower()
        r = rng.choice(KEYBOARD[c]) if c in KEYBOARD else rng.choice("aeiou")
        chars[i] = r.upper() if chars[i].isupper() else r
    elif op == "del" and len(chars) > 3:
        del chars[i]
    elif op == "ins":
        chars.insert(i, rng.choice("aeiournstl"))
    elif op == "swap" and i + 1 < len(chars):
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    elif op == "dbl":
        chars.insert(i, chars[i])
    return "".join(chars)


def corrupt_dob(rng: random.Random, d: dt.date, q: float) -> dt.date | None:
    r = rng.random()
    if r < 0.03 * q:
        return None
    r -= 0.03 * q
    if r < 0.015 * q:
        return dt.date(d.year, 1, 1)                          # placeholder 01/01
    r -= 0.015 * q
    if r < 0.050 * q and d.day <= 12 and d.day != d.month:    # day/month swapped
        return dt.date(d.year, d.day, d.month)
    r -= 0.050 * q
    if r < 0.035 * q:                                         # single digit typo in day or year
        for _ in range(6):
            s = f"{d.year:04d}{d.month:02d}{d.day:02d}"
            k = rng.choice([3, 6, 7, 2]) if rng.random() < 0.9 else rng.randrange(8)
            nd = str((int(s[k]) + rng.choice([-1, 1, 2, -2, 3])) % 10)
            s2 = s[:k] + nd + s[k + 1:]
            try:
                cand = dt.date(int(s2[:4]), int(s2[4:6]), int(s2[6:]))
                if 1900 < cand.year <= 2026:
                    return cand
            except ValueError:
                continue
        return d
    r -= 0.035 * q
    if r < 0.015 * q:                                         # transposed day digits (12 -> 21)
        ds = f"{d.day:02d}"
        try:
            return dt.date(d.year, d.month, int(ds[::-1]))
        except ValueError:
            return d
    return d


def pick_at(hist: list, when: dt.date):
    cur = hist[0][1]
    for start, val in hist:
        if start <= when:
            cur = val
    return cur


# ----------------------------------------------------------------------------- rendering
def fmt_address(a: Address, style: int, rng: random.Random, abbrev: bool, drop_unit: bool) -> str:
    full, short = STREET_TYPES[a.stype]
    st = short if abbrev else full
    if style == 3:
        st = st.upper().rstrip(".")
    unit = "" if drop_unit else a.unit
    s = f"{a.number} {a.street} {st}"
    if unit:
        s += f" {unit}"
    return s


def render(p: Person, src: int, when: dt.date, g: Gen, batch: str, rec_idx: int) -> dict:
    rng = g.rng
    q = QUALITY[src] * (2.4 if "messy" in p.flags else 1.0)
    # ---- name
    last = pick_at(p.last_hist, when)
    first = p.first
    if p.alias_last and rng.random() < 0.6:
        last = p.alias_last
    if p.alias_first and rng.random() < 0.6:
        first = p.alias_first
    if p.pref_nick and rng.random() < 0.55:
        first = p.pref_nick.capitalize()
    elif first.lower() in NICKNAMES and rng.random() < 0.12 * q:
        first = rng.choice(NICKNAMES[first.lower()]).capitalize()
    if rng.random() < 0.11 * q:
        first = mutate_name(rng, first)
        if rng.random() < 0.2:
            first = mutate_name(rng, first)
    if rng.random() < 0.10 * q:
        last = mutate_name(rng, last)
        if rng.random() < 0.2:
            last = mutate_name(rng, last)
    if " " in last and rng.random() < 0.15:                    # spacing / hyphen variants
        last = last.replace(" ", rng.choice(["", "-"]))
    middle = p.middle if (p.middle and rng.random() < 0.7) else ""
    if rng.random() < 0.03:                                    # swapped name parts
        first, last = last, first
    suffix = p.suffix if (p.suffix and rng.random() < (0.55 if p.suffix == "Jr" else 0.12)) else ""

    # ---- dob
    dob = corrupt_dob(rng, p.dob, q)

    # ---- gender
    gender = p.gender
    r = rng.random()
    if r < 0.04:
        gender = ""
    elif r < 0.046:
        gender = "F" if p.gender == "M" else "M"

    # ---- phone
    phone = ""
    if rng.random() >= PHONE_MISSING[src]:
        if p.mobile_hist and rng.random() < 0.5:
            phone = pick_at(p.mobile_hist, when)
        else:
            phone = pick_at(p.landline_hist, when)
        if rng.random() < 0.03 * q:
            k = rng.randrange(len(phone))
            phone = phone[:k] + str(rng.randrange(10)) + phone[k + 1:]
        if rng.random() < 0.06:
            phone = phone[3:]                                  # area code missing

    # ---- address
    addr = pick_at(p.addr_hist, when)
    a_missing = rng.random() < ADDR_MISSING[src]
    street_line = city = state = zp = ""
    if not a_missing:
        abbrev = rng.random() < (0.9 if src in (3, 4) else 0.55)
        street_line = fmt_address(addr, src, rng, abbrev, drop_unit=rng.random() < 0.3)
        if rng.random() < 0.03 * q:
            street_line = mutate_name(rng, street_line)
        if rng.random() < 0.02 * q:                            # house-number typo
            street_line = str(addr.number + rng.choice([1, -1, 10, 100, 2])) + street_line[len(str(addr.number)):]
        city, state, zp = addr.city, addr.state, addr.zip
        if rng.random() < 0.04 * q:
            city = mutate_name(rng, city)
        if rng.random() < 0.07:
            zp = ""
        elif rng.random() < 0.02 * q:
            zp = zp[:4] + str(rng.randrange(10))
        if rng.random() < 0.04:
            city = ""

    # ---- insurance (trailing digits visible; masking char differs by source)
    ins = ""
    if p.has_insurance and rng.random() >= INS_MISSING[src]:
        pol, dep = p.policy, p.dep
        for start, np_, nd in p.policy_hist:
            if start <= when:
                pol, dep = np_, nd
        full = pol + dep
        if rng.random() < 0.04 * q:
            k = rng.randrange(len(full))
            full = full[:k] + str((int(full[k]) + rng.randint(1, 9)) % 10) + full[k + 1:]
        shown = full[-INS_SHOWN[src]:]
        mask = {1: "X", 2: "*", 3: "#", 4: "*", 5: "X"}[src]
        ins = mask * (10 - len(shown)) + shown
        if src == 2:
            ins = shown            # clinic exports only the visible tail

    # ---- email (source 5 only; some blank)
    email = ""
    if src == 5 and p.email and rng.random() < 0.85:
        email = p.email
        if rng.random() < 0.03:
            email = mutate_name(rng, email.split("@")[0]) + "@" + email.split("@")[1]

    if rng.random() < 0.10:                                    # sparse record: extra fields dropped
        for k in rng.sample(["phone", "addr", "ins"], 2):
            if k == "phone":
                phone = ""
            elif k == "addr":
                street_line = city = state = zp = ""
            else:
                ins = ""
    row = dict(source=src, full_name="", first_name="", last_name="", dob_raw="", sex_raw="",
               phone_raw="", address_raw="", city="", state="", zip="", insurance_raw=ins,
               email=email, record_date=when.isoformat(), batch=batch)
    sfx = f" {suffix}" if suffix else ""
    mid = f" {middle}" if middle else ""
    # ---- source specific layout
    if src == 1:      # hospital EHR
        row.update(first_name=first + (f" {middle}" if middle and rng.random() < 0.5 else ""),
                   last_name=last + sfx)
        row["dob_raw"] = dob.isoformat() if dob else ""
        row["sex_raw"] = gender
        if phone:
            row["phone_raw"] = f"({phone[:3]}) {phone[3:6]}-{phone[6:]}" if len(phone) == 10 else phone
        row.update(address_raw=street_line, city=city, state=state, zip=zp)
    elif src == 2:    # clinic
        row["full_name"] = f"{last.upper()}{sfx.upper()}, {first.upper()}{mid.upper()}"
        row["dob_raw"] = dob.strftime("%m/%d/%Y") if dob else ""
        row["sex_raw"] = {"M": "Male", "F": "Female", "": ""}[gender]
        row["phone_raw"] = phone
        row["address_raw"] = ", ".join(x for x in [street_line, city, f"{state} {zp}".strip()] if x)
    elif src == 3:    # lab
        row.update(first_name=first.upper(), last_name=(last + sfx).upper()[:14])
        row["dob_raw"] = dob.strftime("%Y%m%d") if dob else ""
        row["sex_raw"] = {"M": "1", "F": "2", "": "0"}[gender]
        row["phone_raw"] = f"{phone[:3]}.{phone[3:6]}.{phone[6:]}" if len(phone) == 10 else phone
        row.update(address_raw=street_line.upper(), city=city.upper(), zip=zp)
    elif src == 4:    # pharmacy
        row["full_name"] = f"{first}{mid} {last}{sfx}"
        row["dob_raw"] = (f"{dob.day:02d}-{MONTHS[dob.month - 1]}-{dob.year}") if dob else ""
        row["sex_raw"] = gender
        row["phone_raw"] = f"{phone[:3]}-{phone[3:6]}-{phone[6:]}" + (f" x{rng.randint(1, 99)}" if rng.random() < 0.03 else "") if len(phone) == 10 else phone
        row["address_raw"] = ", ".join(x for x in [street_line, city, state, zp] if x)
    else:             # source 5: patient portal (+ email)
        nm = f"{first}{(' ' + middle + '.') if middle else ''} {last}{sfx}"
        row["full_name"] = nm
        row["dob_raw"] = f"{MONTH_FULL[dob.month - 1]} {dob.day}, {dob.year}" if dob else ""
        row["sex_raw"] = {"M": "male", "F": "female", "": "prefer not to say"}[gender]
        row["phone_raw"] = f"+1{phone}" if len(phone) == 10 else phone
        row.update(address_raw=street_line, city=city, state=state, zip=zp)
    return row


# ----------------------------------------------------------------------------- driver
def make_records(g: Gen, people: list[Person]):
    rng = g.rng
    rows, truth = [], []
    for p in people:
        n_base = rng.choices([1, 2, 3, 4, 5, 6], [0.30, 0.27, 0.19, 0.12, 0.07, 0.05])[0]
        plan = []
        for _ in range(n_base):
            src = rng.choices([1, 2, 3, 4], [SOURCE_W[i] for i in (1, 2, 3, 4)])[0]
            plan.append((src, g.rand_date(BASE_START, BASE_END), "base"))
        if rng.random() < 0.20:
            plan.append((5, g.rand_date(BASE_START, BASE_END), "src5"))
        if rng.random() < 0.13:
            for _ in range(rng.choice([1, 1, 2])):
                plan.append((rng.choices([1, 2, 3, 4, 5], [0.27, 0.22, 0.22, 0.17, 0.12])[0],
                             g.rand_date(LATE_START, LATE_END), "late"))
        for k, (src, when, batch) in enumerate(plan):
            rows.append(render(p, src, when, g, batch, k))
            truth.append(p)
    return rows, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--people", type=int, default=66000)
    ap.add_argument("--out", default=str(ROOT / "data"))
    a = ap.parse_args()
    g = Gen(a.seed)
    people = build_population(g, a.people)
    rows, owners = make_records(g, people)
    # shuffle so file order leaks nothing about entities
    order = list(range(len(rows)))
    g.rng.shuffle(order)
    out = Path(a.out)
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    cols = ["record_id", "source", "full_name", "first_name", "last_name", "dob_raw", "sex_raw",
            "phone_raw", "address_raw", "city", "state", "zip", "insurance_raw", "email",
            "record_date", "batch"]
    ent_ids = list(range(len(people)))
    g.rng.shuffle(ent_ids)
    with open(out / "records" / "all_records.csv", "w", newline="", encoding="utf-8") as f1, \
         open(out / "truth" / "truth_all.csv", "w", newline="", encoding="utf-8") as f2:
        w1 = csv.DictWriter(f1, fieldnames=cols)
        w1.writeheader()
        w2 = csv.writer(f2)
        w2.writerow(["record_id", "entity_id", "household_id", "flags"])
        for new_id, i in enumerate(order, start=1):
            r = rows[i]
            p = owners[i]
            r = {"record_id": new_id, **r}
            w1.writerow(r)
            w2.writerow([new_id, f"E{ent_ids[p.pid]:06d}", f"H{p.household:06d}", "|".join(sorted(p.flags))])
    print(f"people={len(people)} records={len(rows)} -> {out}")


if __name__ == "__main__":
    main()
