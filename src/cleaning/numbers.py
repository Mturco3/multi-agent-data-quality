"""Checks that a cleaner reformats a number without changing it.

The other validation steps look at the format of an output. These helpers compare
the number written in the raw value with the number in the cleaned value, and
detect period keys (YYYYMM) whose month is not stated in the raw value.
A raw value that can be read in more than one way is accepted in each of them,
and a value with several separate numbers, such as a date, is not checked.
"""

from __future__ import annotations

import math
import re

NUMBER_TOKEN = re.compile(r"\d(?:[\d.,' \u00a0\u202f]*\d)?")
GROUP_SEPARATORS = "[ '\u00a0\u202f]"
MULTIPLIER_WORDS = {"k", "m", "b", "bn", "mio", "mln", "mld", "mila", "milione", "milioni", "miliardo", "miliardi", "thousand", "million", "millions", "billion", "billions"}
MONTH_NAMES = (
    ("gennaio", "january"),
    ("febbraio", "february"),
    ("marzo", "march"),
    ("aprile", "april"),
    ("maggio", "may"),
    ("giugno", "june"),
    ("luglio", "july"),
    ("agosto", "august"),
    ("settembre", "september"),
    ("ottobre", "october"),
    ("novembre", "november"),
    ("dicembre", "december")
)


def find_stated_month(text: str) -> int | None:
    """Return the month named in a text (Italian or English, also abbreviated), or None."""
    for word in re.findall(r"[^\W\d_]+", text.lower()):
        for month, names in enumerate(MONTH_NAMES, start=1):
            if len(word) >= 3 and any(name.startswith(word) for name in names):
                return month
    return None


def read_unsigned_token(token: str) -> set[float]:
    """Return every value that a digit token with separators can stand for."""
    grouped = re.fullmatch(rf"\d{{1,3}}(?:{GROUP_SEPARATORS}\d{{3}})+(?:[.,]\d+)?", token)
    if grouped:
        token = re.sub(GROUP_SEPARATORS, "", token)
    if token.isdecimal():
        return {float(token)}
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", token):
        return {float(token.replace(".", "").replace(",", "."))}
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+\.\d+", token):
        return {float(token.replace(",", ""))}
    readings = set()
    if re.fullmatch(r"\d+[.,]\d+", token):
        readings.add(float(token.replace(",", ".")))
    if re.fullmatch(r"\d{1,3}(?:(?:\.\d{3})+|(?:,\d{3})+)", token):
        readings.add(float(token.replace(".", "").replace(",", "")))
    return readings


def read_numbers(text: str) -> set[float]:
    """Return the possible values of the only number in a text; empty when it is not clear."""
    text = text.strip().replace("\u2212", "-")
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d+", text):
        return {float(text)}
    tokens = list(NUMBER_TOKEN.finditer(text))
    words = set(re.findall(r"[^\W\d_]+", text.lower()))
    if len(tokens) != 1 or words & MULTIPLIER_WORDS:
        return set()
    token = tokens[0]
    before = text[:token.start()]
    after = text[token.end():]
    readings = read_unsigned_token(token.group())
    if before.endswith((".", ",")) and token.group().isdecimal():
        readings.add(float(f"0.{token.group()}"))
        before = before[:-1]
    if "%" in after:
        readings |= {value / 100 for value in readings}
    negative = {-value for value in readings}
    has_minus = re.search(r"(?:^|[\s(€$£])-\s*[€$£]?\s*$", before)
    unclear_minus = re.search(r"\S\s+-\s+$", before) or after.strip().startswith(("-", ")"))
    if unclear_minus:
        return readings | negative
    return negative if has_minus else readings


def find_number_problem(original: str, cleaned: str) -> str | None:
    """Return why a cleaned number does not match the raw value, or None when it is fine."""
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cleaned):
        return None
    readings = read_numbers(original)
    if not readings:
        return None
    result = float(cleaned)
    if any(math.isclose(result, value, rel_tol=1e-9, abs_tol=1e-9) for value in readings):
        return None
    month = find_stated_month(original)
    if month is not None and result == month:
        return None
    # A two-digit year may be written with four digits
    years = {value for value in readings if 1900 <= value <= 2099 and value.is_integer()}
    for value in readings:
        if 0 <= value <= 99 and value.is_integer():
            years |= {1900 + value, 2000 + value}
    if result in years and len(cleaned) == 4:
        return None
    # Year and month written together, such as 2024.01 or 01 2024
    token = NUMBER_TOKEN.search(original).group()
    parts = re.split(r"\D+", token)
    if len(parts) == 2:
        year, number = sorted(parts, key=len, reverse=True)
        if re.fullmatch(r"(?:19|20)\d{2}", year) and re.fullmatch(r"0?[1-9]|1[0-2]", number) and cleaned == f"{year}{number:0>2}":
            return None
    if re.fullmatch(r"\d{6}", cleaned) and float(cleaned[:4]) in years:
        if month == int(cleaned[4:]):
            return None
        return "the month is not in the original value"
    return "the number would change"
