"""Regenerate the deliberately dirty test fixtures (development helper only).

Run:  python tests/data/make_fixture.py
The generated CSVs are committed so tests are deterministic and offline.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

FIRST = ["José", "Élodie", "François", "Anaïs", "Luc", "Marie", "Théo", "Inès", "Paul", "Céline"]
LAST = ["Dubois", "Martín", "Lemoine", "García", "Bernard", "Petit", "Robert", "Moreau", "Étienne", "Faure"]
CITIES = ["Paris", "Lyon", "Marseille", "Bordeaux", "Lille", "Toulouse"]
# Base countries with variants for testing
COUNTRIES = ["France"] * 65 + ["Germany"] * 25 + ["España"] * 15 + ["Italy"] * 8
SEGMENTS = ["Retail"] * 70 + ["Wholesale"] * 20 + ["online"] * 10


def amount(rng: random.Random) -> str:
    euros = rng.randint(0, 3000)
    cents = rng.randint(0, 99)
    style = rng.randint(0, 4)
    if style == 0:
        return f"{euros}.{rng.randint(1,9)}{rng.randint(0,9)}{rng.randint(0,9)},{cents:02d}"
    if style == 1:
        return f"{euros} {rng.randint(1,9)}{rng.randint(0,9)}{rng.randint(0,9)},{cents:02d}"
    return f"{euros},{cents:02d}"


def build(seed: int, *, new_city_variants: bool = False) -> list[list[str]]:
    rng = random.Random(seed)
    rows = []
    header = [
        "customer_id", "email", "full_name", "country", "city", "monthly_spend",
        "age", "segment", "zip_code", "external_ref", "notes",
    ]
    rows.append(header)
    for i in range(200):
        cid = f"{1000 + i:06d}"
        email = f"user{i + 1}@example.com"
        # Name with deterministic whitespace/case/accent patterns for testing
        name = f"{FIRST[i % len(FIRST)]} {LAST[(i * 7) % len(LAST)]}"
        # guarantee leading/trailing whitespace on full_name (rows 0, 17, 34, 51, 68, 85, 102, 119, 136, 153, 170, 187)
        if i % 17 == 0:
            name = "  " + name + "  "
        # guarantee uppercase on every 23rd row
        if i % 23 == 0:
            name = name.upper()
        # guarantee swapcase on every 7th row
        if i % 7 == 0:
            name = name.swapcase()
        # Accented variant: "Frañce" on rows where i%29==0 and country=France
        country = COUNTRIES[i % len(COUNTRIES)]
        # guarantee trailing space on every 11th row
        if i % 11 == 0:
            country = country + " "
        # guarantee uppercase on every 19th row
        if i % 19 == 0:
            country = country.upper()
        # "Frañce" variant on rows i%29==0 for France
        if i % 29 == 0 and country == "France":
            country = "Frañce"
        # "espana" (lowercase) variant on rows i%31==0 for España
        if i % 31 == 0 and country == "España":
            country = "espana"
        # swapcase on country for every 13th row
        if i % 13 == 0:
            country = country.swapcase()
        # City variants: lowercase on every 12th row
        city = CITIES[i % len(CITIES)]
        if new_city_variants and i % 12 == 0:
            city = city.lower() if i % 24 == 0 else city.upper()
        # Age: guaranteed "?" on every 13th row (missing token), empty string on every 37th
        age = str(rng.randint(18, 72))
        if i % 13 == 0:
            age = "?"  # missing token
        if i % 37 == 0:
            age = ""  # empty = disguised missing token
        # Segment with deterministic patterns
        segment = SEGMENTS[i % len(SEGMENTS)]
        # uppercase on every 9th row
        if i % 9 == 0:
            segment = segment.upper()
        # "N/A" on every 15th row (missing token)
        if i % 15 == 0:
            segment = "N/A"  # missing token
        # Notes: some empty (disguised missing), some with content
        if i % 5 == 0:
            notes = ""  # empty = disguised missing token
        elif i in (5, 77):
            notes = "call back"
        else:
            notes = "review pending"
        # Monthly spend: mostly numeric text (decimal commas), sprinkled with
        # disguised missing tokens that must be detected separately.
        spend = amount(rng)
        if i % 21 == 0:
            spend = "N/A"  # disguised missing token
        elif i % 14 == 0:
            spend = ""  # empty = disguised missing token
        elif i % 23 == 0:
            spend = "?"  # another disguised missing token
        rows.append([
            cid, email, name, country, city, spend, age, segment,
            f"{rng.randint(1, 95000):05d}", f"REF-{i + 1:05d}", notes,
        ])

    # Exact duplicate rows (all columns identical).
    for source in (30, 90, 150):
        rows.append(list(rows[source + 1]))

    # Key-based duplicates: same e-mail, different record details.
    for source in (10, 40, 70):
        row = list(rows[source + 1])
        row[0] = f"{9000 + source:06d}"
        row[2] = "Doublon " + row[2]
        row[5] = "42,00"
        row[6] = "44"
        row[9] = f"REF-X{source:05d}"
        rows.append(row)
    return rows


def write(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="cp1252", newline="") as handle:
        csv.writer(handle, delimiter=";", lineterminator="\n").writerows(rows)


if __name__ == "__main__":
    write(HERE / "messy_customers.csv", build(7))
    write(HERE / "messy_customers_next_month.csv", build(99, new_city_variants=True))
    for name in ("messy_customers.csv", "messy_customers_next_month.csv"):
        p = HERE / name
        print(f"{name}: {p.stat().st_size} bytes, {sum(1 for _ in p.open(encoding='cp1252'))} lines")
