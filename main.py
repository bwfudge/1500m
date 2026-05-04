import re
from pathlib import Path
from typing import Optional, Union
import fitz  # PyMuPDF
import pandas as pd

PDF_DIR = Path("PDF")
OUTPUT_CSV = "output_long.csv"
EVENT = "1500m"
COMPETITION_NAME = None

DISTANCES = [
    100, 200, 300, 400, 500, 600, 700, 800,
    900, 1000, 1100, 1200, 1300, 1400, 1500
]


def time_to_seconds(t: str) -> float:
    t = t.strip()
    if ":" in t:
        m, s = t.split(":")
        return int(m) * 60 + float(s)
    return float(t)


def extract_pdf_text(pdf_path: Union[Path, str]) -> str:
    doc = fitz.open(str(pdf_path))
    return "\n".join([page.get_text("text") for page in doc])


def extract_event_location(text: str) -> Optional[str]:
    """Extract the venue/location line, e.g. 'Qatar SC Stadium - Doha (QAT)'."""
    if "Stade de France" in text and "Olympics" in text:
        return "Stade de France - Paris (FRA)"

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in lines:
        if " - " in line and re.search(r"\([A-Z]{3}\)$", line):
            return line
    for line in lines:
        if re.search(r"\([A-Z]{3}\)$", line):
            return line
    return None


def extract_event_date(text: str) -> Optional[str]:
    """Extract event date like '16th May 2025' and convert to YYYY-MM-DD."""
    month_map = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
        "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4,
        "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8,
        "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
    }

    date_patterns = [
        r"^([0-9]{1,2})(?:st|nd|rd|th)\s+([A-Za-z]+)\s+([0-9]{4})$",
        r"^([0-9]{1,2})\s+([A-Z][a-z]+)\s+([0-9]{4})$",
        r"^([0-9]{1,2})\s+(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+([0-9]{4})$",
        r"^(?:MON|TUE|WED|THU|FRI|SAT|SUN)\s+([0-9]{1,2})\s+(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+([0-9]{4})$",
    ]

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in lines:
        line = re.sub(r"\s+", " ", line)
        for pattern in date_patterns:
            date_match = re.match(pattern, line)
            if date_match:
                day = int(date_match.group(1))
                month = month_map.get(date_match.group(2))
                year = int(date_match.group(3))
                if month is not None:
                    return f"{year:04d}-{month:02d}-{day:02d}"

    date_match = re.search(
        r"\b([0-9]{1,2})(?:st|nd|rd|th)\s+([A-Za-z]+)\s+([0-9]{4})\b",
        text,
    )
    if date_match:
        day = int(date_match.group(1))
        month = month_map.get(date_match.group(2))
        year = int(date_match.group(3))
        if month is not None:
            return f"{year:04d}-{month:02d}-{day:02d}"

    plain_date_match = re.search(
        r"\b([0-9]{1,2})\s+([A-Z][a-z]+)\s+([0-9]{4})\b",
        text,
    )
    if plain_date_match:
        day = int(plain_date_match.group(1))
        month = month_map.get(plain_date_match.group(2))
        year = int(plain_date_match.group(3))

        if month is not None:
            return f"{year:04d}-{month:02d}-{day:02d}"

        return None

    short_date_match = re.search(
        r"\b([0-9]{1,2})\s+(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+([0-9]{4})\b",
        text,
    )
    if not short_date_match:
        return None

    day = int(short_date_match.group(1))
    month_str = short_date_match.group(2)
    year = int(short_date_match.group(3))

    month = month_map.get(month_str)
    if month is None:
        return None

    return f"{year:04d}-{month:02d}-{day:02d}"


def parse_cum_time_with_position(value: str):
    match = re.match(r"^(\d+:\d{2}\.\d{1,2}|\d{1,2}\.\d{1,2})\s+\((=?\d+)\)$", value)
    if not match:
        return None
    return match.group(1), int(match.group(2).lstrip("="))


def competition_from_source(source_file: str) -> str:
    if "World_Championships" in source_file:
        return "Worlds"
    if "Olympics" in source_file:
        return "Olympics"
    return "Diamond League"


def parse_world_athletics_analysis(
    text: str,
    event_name: str,
    event_location: Optional[str],
    event_date: Optional[str],
    source_file: str,
):
    """Parse World Athletics/SEIKO race-analysis PDFs."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    rows = []
    athlete_start = re.compile(r"^\d{1,2}$")
    bib = re.compile(r"^\d{3,4}$")
    result_time = re.compile(r"^\d+:\d{2}\.\d{1,2}$")
    dob = re.compile(r"^\d{1,2} [A-Z][a-z]{2} \d{2}$")
    nat = re.compile(r"^[A-Z]{3}$")

    i = 0
    while i < len(lines) - 5:
        if not (
            athlete_start.match(lines[i])
            and bib.match(lines[i + 1])
            and result_time.match(lines[i + 3])
        ):
            i += 1
            continue

        rank = int(lines[i])
        name = re.sub(r"\s+", " ", lines[i + 2])
        result = lines[i + 3]
        j = i + 4

        while j < len(lines) and not dob.match(lines[j]):
            j += 1
        if j >= len(lines) - 1 or not nat.match(lines[j + 1]):
            i += 1
            continue

        nat_code = lines[j + 1]
        j += 2
        parsed = []

        for distance_index in range(1, 15):
            if j + 2 >= len(lines):
                break

            cum = parse_cum_time_with_position(lines[j])
            if not cum or lines[j + 1] != str(distance_index):
                break

            split_text = lines[j + 2]
            if not re.match(r"^\d{1,2}\.\d{1,2}$", split_text):
                break

            parsed.append((cum[0], time_to_seconds(cum[0]), cum[1], float(split_text)))
            j += 3

        if len(parsed) == 14:
            final_split = None
            if j < len(lines) and re.match(r"^\d{1,2}\.\d{1,2}$", lines[j]):
                final_split = float(lines[j])

            for index, (cum_time, cum_sec, position, split) in enumerate(parsed):
                rows.append({
                    "event": event_name,
                    "location": event_location,
                    "date": event_date,
                    "source_file": source_file,
                    "name": name,
                    "nat": nat_code,
                    "rank": rank,
                    "official_result": result,
                    "distance": DISTANCES[index],
                    "cum_time": cum_time,
                    "cum_sec": cum_sec,
                    "position": position,
                    "split": split,
                })

            result_sec = time_to_seconds(result)
            if final_split is None:
                final_split = round(result_sec - parsed[-1][1], 2)

            rows.append({
                "event": event_name,
                "location": event_location,
                "date": event_date,
                "source_file": source_file,
                "name": name,
                "nat": nat_code,
                "rank": rank,
                "official_result": result,
                "distance": 1500,
                "cum_time": result,
                "cum_sec": result_sec,
                "position": rank,
                "split": final_split,
            })

            i = j + 1
        else:
            i += 1

    return rows


def parse_olympic_analysis(
    text: str,
    event_name: str,
    event_location: Optional[str],
    event_date: Optional[str],
    source_file: str,
):
    """Parse Olympic OMEGA/Tissot-style race-analysis PDFs."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    rows = []
    athlete_start = re.compile(r"^\d{1,2}$")
    bib = re.compile(r"^\d{3,4}$")
    nat = re.compile(r"^[A-Z]{3}$")
    result_time = re.compile(r"^\d+:\d{2}\.\d{1,2}$")
    time_value = re.compile(r"^(\d+:\d{2}\.\d{1,2}|\d{1,2}\.\d{1,2})$")
    position_value = re.compile(r"^\(=?(\d+)\)$")

    i = 0
    while i < len(lines) - 5:
        if not (
            athlete_start.match(lines[i])
            and bib.match(lines[i + 1])
            and nat.match(lines[i + 3])
            and result_time.match(lines[i + 4])
        ):
            i += 1
            continue

        rank = int(lines[i])
        name = re.sub(r"\s+", " ", lines[i + 2])
        nat_code = lines[i + 3]
        result = lines[i + 4]
        j = i + 5

        while j + 1 < len(lines) and not (
            time_value.match(lines[j]) and position_value.match(lines[j + 1])
        ):
            if athlete_start.match(lines[j]) and j + 4 < len(lines) and bib.match(lines[j + 1]):
                break
            j += 1

        parsed = []
        prev_cum_sec = None
        for distance_index in range(len(DISTANCES)):
            if j + 1 >= len(lines):
                break

            if not time_value.match(lines[j]):
                break
            position_match = position_value.match(lines[j + 1])
            if not position_match:
                break

            cum_time = lines[j]
            cum_sec = time_to_seconds(cum_time)
            position = int(position_match.group(1))
            j += 2

            explicit_split = None
            next_line_starts_cum = (
                j + 1 < len(lines)
                and time_value.match(lines[j])
                and position_value.match(lines[j + 1])
            )
            if (
                distance_index > 0
                and j < len(lines)
                and re.match(r"^\d{1,2}\.\d{1,2}$", lines[j])
                and not next_line_starts_cum
            ):
                explicit_split = float(lines[j])
                j += 1

            if distance_index == 0:
                split = explicit_split if explicit_split is not None else cum_sec
            elif explicit_split is not None:
                split = explicit_split
            else:
                split = round(cum_sec - prev_cum_sec, 2)

            parsed.append((cum_time, cum_sec, position, split))
            prev_cum_sec = cum_sec

        if len(parsed) >= 14:
            for index, (cum_time, cum_sec, position, split) in enumerate(parsed[:15]):
                rows.append({
                    "event": event_name,
                    "location": event_location,
                    "date": event_date,
                    "source_file": source_file,
                    "name": name,
                    "nat": nat_code,
                    "rank": rank,
                    "official_result": result,
                    "distance": DISTANCES[index],
                    "cum_time": cum_time,
                    "cum_sec": cum_sec,
                    "position": position,
                    "split": split,
                })
            i = j
        else:
            i += 1

    return rows


def clean_text(text: str) -> str:
    # Remove header/metadata sections more carefully
    patterns = [
        r"Wanda Diamond League.*?START TIME\s*\n",
        r"Website:.*\n",
        r"printed at.*\n",
        r"(?:WORLD RECORD|AREA RECORD|DIAMOND LEAGUE RECORD|MEETING RECORD|WORLD LEAD)[^\n]*\n",
        r"^\s*Rank\s+Name\s+Nat\s+Result\s+Time Behind\s*$",
        r"^\s*100m\s+200m\s+300m\s+400m\s+500m\s+600m\s+700m\s+800m\s+900m\s+1000m\s*$",
        r"^\s*1100m\s+1200m\s+1300m\s+1400m\s+Finish\s*$",
        r"^\s*Page \d+ of \d+\s*$",
        r"^\s*Weather conditions\s*$",
        r"^\s*Temperature:.*$",
        r"^\s*Legend\s*$",
        r"^\s*DNF Did Not Finish.*$",
    ]
    for p in patterns:
        text = re.sub(p, "", text, flags=re.MULTILINE)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def split_blocks(text: str):
    """Split text into athlete blocks using rank-only lines as separators."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    blocks = []
    current = []
    rank_pattern = re.compile(r"^\d+$")

    for line in lines:
        if rank_pattern.match(line):
            if current:
                blocks.append(current)
            current = [line]
        else:
            if current:
                current.append(line)

    if current:
        blocks.append(current)

    return blocks


def parse_header(block):
    """Parse rank, name, country, and result from a block."""
    if len(block) < 4:
        return None

    try:
        rank = int(block[0].strip())
    except ValueError:
        return None

    name = block[1].strip()
    nat = block[2].strip()
    result = block[3].strip()

    if nat == "DNF" or result in {"SB", "PB", "PM"}:
        return None

    return {
        "rank": rank,
        "name": name,
        "nat": nat,
        "result": result,
    }


def parse_block(block, meta, event_name, event_location, event_date, source_file):
    """Parse cumulative times, positions, and individual 100 m splits."""
    data_start = 4
    while data_start < len(block) and block[data_start].strip().upper() in {"SB", "PB", "PM"}:
        data_start += 1

    data_lines = block[data_start:]
    if not data_lines:
        return []

    body = " ".join(data_lines)

    cum_pattern = re.compile(r"(\d+:\d{2}\.\d{1,2}|\d{1,2}\.\d)\s+\((\d+)\)")
    cums = list(cum_pattern.finditer(body))

    if len(cums) < 5:
        return []

    rows = []
    prev_cum_sec = None

    for i, match in enumerate(cums[:15]):
        cum_time = match.group(1)
        cum_sec = time_to_seconds(cum_time)
        position = int(match.group(2))

        if prev_cum_sec is None:
            split = cum_sec
        else:
            split = round(cum_sec - prev_cum_sec, 1)

        rows.append({
            "event": event_name,
            "location": event_location,
            "date": event_date,
            "source_file": source_file,
            "name": meta["name"],
            "nat": meta["nat"],
            "rank": meta["rank"],
            "official_result": meta["result"],
            "distance": DISTANCES[i] if i < len(DISTANCES) else None,
            "cum_time": cum_time,
            "cum_sec": cum_sec,
            "position": position,
            "split": split,
        })

        prev_cum_sec = cum_sec

    return rows


def phase(distance):
    if distance <= 400:
        return "early"
    if distance <= 1100:
        return "mid"
    return "late"


def main():
    pdf_files = sorted(PDF_DIR.glob("*.pdf")) + sorted(PDF_DIR.glob("*.PDF"))
    if not pdf_files:
        print(f"No PDF files found in {PDF_DIR.resolve()}")
        return

    event_name = EVENT
    all_rows = []

    for pdf_path in pdf_files:
        print(f"Processing {pdf_path.name}...")
        text = extract_pdf_text(pdf_path)
        event_location = extract_event_location(text)
        event_date = extract_event_date(text)

        if "Olympics" in pdf_path.name:
            event_location = "Stade de France - Paris (FRA)"
            event_date = "2024-08-06"

        if "World_Championships" in pdf_path.name:
            rows = parse_world_athletics_analysis(
                text,
                event_name,
                event_location,
                event_date,
                pdf_path.name,
            )
            print(f"  Parsed {len(rows) // len(DISTANCES)} World Athletics athlete blocks")
            all_rows.extend(rows)
            continue

        if "Olympics" in pdf_path.name:
            rows = parse_olympic_analysis(
                text,
                event_name,
                event_location,
                event_date,
                pdf_path.name,
            )
            print(f"  Parsed {len(rows) // len(DISTANCES)} Olympic athlete blocks")
            all_rows.extend(rows)
            continue

        text = clean_text(text)

        blocks = split_blocks(text)
        print(f"  Found {len(blocks)} athlete blocks")

        for block in blocks:
            try:
                meta = parse_header(block)
                if not meta:
                    continue

                rows = parse_block(block, meta, event_name, event_location, event_date, pdf_path.name)
                if not rows:
                    print(f"  Skipping incomplete athlete: {meta['name']}")
                    continue

                all_rows.extend(rows)
            except Exception as e:
                print(f"  Error parsing block in {pdf_path.name}: {e}")
                print(f"  Block content: {block}")

    df = pd.DataFrame(all_rows)

    if df.empty:
        print("No data parsed.")
        return

    df = df.sort_values(["source_file", "name", "distance"]).reset_index(drop=True)
    df["competition"] = df["source_file"].apply(competition_from_source)
    df["pos_change"] = df.groupby(["source_file", "name"])["position"].diff()
    df["split_change"] = df.groupby(["source_file", "name"])["split"].diff()
    df["phase"] = df["distance"].apply(phase)

    df.to_csv(OUTPUT_CSV, index=False)

    print(df.head(20))
    print(f"Saved {OUTPUT_CSV}")
    print("Saved output_long.csv")


if __name__ == "__main__":
    main()
