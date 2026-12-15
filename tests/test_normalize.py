from pm.nicknames import canonical_candidates, is_nickname_pair
from pm.normalize import normalize_record, parse_dob, norm_phone, split_name_fields


def test_dob_formats_per_source():
    assert str(parse_dob("1985-03-04", 1)) == "1985-03-04"
    assert str(parse_dob("03/04/1985", 2)) == "1985-03-04"          # MM/DD/YYYY
    assert str(parse_dob("19850304", 3)) == "1985-03-04"
    assert str(parse_dob("04-Mar-1985", 4)) == "1985-03-04"
    assert str(parse_dob("March 4, 1985", 5)) == "1985-03-04"


def test_dob_garbage_is_none_not_exception():
    for bad in ("", "n/a", "31/31/2000", "2099-01-01", "1850-01-01", "13/45/1999"):
        assert parse_dob(bad, 2) is None


def test_name_layouts():
    assert split_name_fields(2, "SMITH JR, JOHN A", "", "")[:4] == ("john", "a", "smith", "jr")
    assert split_name_fields(4, "John A Smith", "", "")[:3] == ("john", "a", "smith")
    assert split_name_fields(5, "Maria De La Cruz", "", "")[:3] == ("maria", "", "delacruz")
    assert split_name_fields(1, "", "Mary Ann", "O'Brien")[:3] == ("maryann", "", "obrien")


def test_phone_and_missing():
    assert norm_phone("+1 (555) 123-4567") == "5551234567"
    assert norm_phone("555.123.4567 x12") == "5551234567"
    assert norm_phone("12345") == ""


def test_normalize_record_is_total():
    n = normalize_record({"source": 3, "first_name": "", "last_name": "", "dob_raw": "??", "record_date": ""})
    assert n["first"] == "" and n["dob"] == "" and n["phone"] == ""


def test_address_blob_and_unit_removed():
    n = normalize_record({"source": 2, "full_name": "DOE, JANE", "address_raw": "12 Maple Street Apt 4, Springfield, IL 62704"})
    assert n["house_no"] == "12" and n["street_name"] == "maple" and n["zip"] == "62704" and n["city"] == "springfield"


def test_insurance_partial_digits():
    assert normalize_record({"source": 1, "first_name": "a", "insurance_raw": "XXXX345678"})["ins_digits"] == "345678"


def test_nickname_table():
    assert is_nickname_pair("bob", "robert") and is_nickname_pair("liz", "elizabeth")
    assert not is_nickname_pair("john", "mary")
    assert "samuel" in canonical_candidates("sam") and "samantha" in canonical_candidates("sam")
