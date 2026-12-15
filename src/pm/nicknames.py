"""Given-name nickname table (canonical name -> common short forms).

Used in two places: the data generator (to *inject* nickname noise) and the
matcher (to *recognise* it). The matcher only uses `canonical_first()`; the
generator additionally uses `NICKNAMES` directly. Keeping one table means the
model is not "surprised" by nicknames the generator can emit, which is an
assumption we document in DATA.md (real-world nickname coverage is wider).
"""
from __future__ import annotations

NICKNAMES: dict[str, list[str]] = {
    # male
    "james": ["jim", "jimmy", "jamie"], "john": ["jack", "johnny", "jon"],
    "robert": ["bob", "rob", "bobby", "robbie"], "michael": ["mike", "mikey", "mick"],
    "william": ["bill", "will", "billy", "willy"], "david": ["dave", "davey"],
    "richard": ["rick", "dick", "rich", "ricky"], "joseph": ["joe", "joey"],
    "thomas": ["tom", "tommy"], "charles": ["charlie", "chuck", "chas"],
    "christopher": ["chris", "topher", "kit"], "daniel": ["dan", "danny"],
    "matthew": ["matt", "matty"], "anthony": ["tony", "ant"],
    "donald": ["don", "donnie"], "steven": ["steve", "stevie"],
    "andrew": ["andy", "drew"], "kenneth": ["ken", "kenny"],
    "joshua": ["josh"], "kevin": ["kev"], "brian": ["bri"],
    "edward": ["ed", "eddie", "ted", "ned"], "ronald": ["ron", "ronnie"],
    "timothy": ["tim", "timmy"], "jeffrey": ["jeff", "geoff"],
    "gregory": ["greg", "gregg"], "nicholas": ["nick", "nicky"],
    "benjamin": ["ben", "benny", "benji"], "samuel": ["sam", "sammy"],
    "patrick": ["pat", "paddy", "rick"], "alexander": ["alex", "xander", "sandy"],
    "jonathan": ["jon", "jonny", "nathan"], "stephen": ["steve", "steph"],
    "lawrence": ["larry", "laurie"], "raymond": ["ray"],
    "frederick": ["fred", "freddy", "fritz"], "theodore": ["ted", "theo", "teddy"],
    "walter": ["walt", "wally"], "albert": ["al", "bert", "bertie"],
    "gerald": ["gerry", "jerry"], "harold": ["harry", "hal"],
    "henry": ["hank", "harry", "hal"], "douglas": ["doug", "dougie"],
    "peter": ["pete", "petey"], "eugene": ["gene"], "leonard": ["leo", "len", "lenny"],
    "nathaniel": ["nate", "nat", "nathan"], "zachary": ["zach", "zack"],
    "russell": ["russ", "rusty"], "phillip": ["phil", "pip"], "vincent": ["vince", "vinny"],
    "francis": ["frank", "frankie", "fran"], "arthur": ["art", "artie"],
    "bernard": ["bernie", "barney"], "marcus": ["marc", "mark"],
    # female
    "mary": ["molly", "polly", "mae"], "patricia": ["pat", "patty", "trish", "tricia"],
    "jennifer": ["jen", "jenny", "jenn"], "linda": ["lin", "lindy"],
    "elizabeth": ["liz", "beth", "lizzie", "betty", "eliza", "libby"],
    "barbara": ["barb", "babs", "barbie"], "susan": ["sue", "susie", "suzy"],
    "jessica": ["jess", "jessie"], "sarah": ["sally", "sadie"],
    "karen": ["kari", "kay"], "nancy": ["nan", "nance"],
    "margaret": ["maggie", "meg", "peggy", "marge", "greta"],
    "lisa": ["liz", "lise"], "betty": ["bet", "betsy"],
    "dorothy": ["dot", "dottie", "dolly"], "sandra": ["sandy", "sandi"],
    "ashley": ["ash"], "kimberly": ["kim", "kimmy"], "donna": ["donny"],
    "emily": ["em", "emmy", "millie"], "michelle": ["shelly", "mich", "mish"],
    "carol": ["carrie", "caro"], "amanda": ["mandy", "manda"],
    "melissa": ["mel", "missy", "lissa"], "deborah": ["deb", "debbie", "debra"],
    "stephanie": ["steph", "stevie"], "rebecca": ["becky", "becca"],
    "sharon": ["shari"], "cynthia": ["cindy", "cyndi"], "kathleen": ["kathy", "kate", "katie"],
    "amy": ["aimee"], "angela": ["angie"], "shirley": ["shirl"],
    "anna": ["annie", "ann", "anne"], "brenda": ["bren"], "pamela": ["pam", "pammy"],
    "nicole": ["nikki", "nic", "cole"], "samantha": ["sam", "sammy", "sami"],
    "katherine": ["kate", "kathy", "katie", "kat", "kitty"],
    "christine": ["chris", "christy", "tina"], "catherine": ["cathy", "cat", "katie", "cate"],
    "virginia": ["ginny", "ginger", "jinny"], "victoria": ["vicky", "vic", "tori"],
    "jacqueline": ["jackie", "jacky"], "judith": ["judy", "jude"],
    "rachel": ["rach", "rae"], "diane": ["di", "dee"], "alexandra": ["alex", "lexi", "sandra"],
    "abigail": ["abby", "gail"], "frances": ["fran", "frankie", "franny"],
    "eleanor": ["ellie", "nell", "nora", "elle"], "josephine": ["josie", "jo", "josey"],
    "theresa": ["terri", "tess", "tessa", "terry"], "gabrielle": ["gabby", "gabi", "ella"],
    "natalie": ["nat", "nattie"], "olivia": ["liv", "livvy", "ollie"], "isabella": ["bella", "izzy", "isa"],
    "madeline": ["maddie", "maddy", "lena"], "charlotte": ["charlie", "lottie", "char"],
}

# reverse lookup: short form -> set of canonical names it may stand for
_REVERSE: dict[str, set[str]] = {}
for _canon, _shorts in NICKNAMES.items():
    for _s in _shorts:
        _REVERSE.setdefault(_s, set()).add(_canon)


def canonical_candidates(name: str) -> set[str]:
    """All canonical names a given (possibly nickname) token may map to."""
    name = name.lower()
    out = set(_REVERSE.get(name, ()))
    if name in NICKNAMES:
        out.add(name)
    return out or {name}


def canonical_first(name: str) -> str:
    """A deterministic single canonical form (alphabetically smallest candidate).

    Ambiguous nicknames (e.g. "sam" -> samuel/samantha, "chris") resolve to a
    fixed choice; the pair feature `nickname_match` uses set intersection of
    `canonical_candidates` rather than this single value, so ambiguity does not
    cause false mismatches.
    """
    return min(canonical_candidates(name))


def is_nickname_pair(a: str, b: str) -> bool:
    """True if a and b can denote the same given name (one may be a nickname)."""
    if not a or not b:
        return False
    if a == b:
        return True
    return bool(canonical_candidates(a) & canonical_candidates(b))
