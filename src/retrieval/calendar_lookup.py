import re
from .settings import VALIDATION_MESSAGE, SHOW_PERFORMANCE
from .evidence import normalize_text, clean_source_name


def calendar_answer(question):
    from datetime import datetime
    from .retriever import COLLECTIONS

    q = normalize_text(question).rstrip("?. ")

    # QUESTION PATTERNS
    def unique(pattern):
        values = set(re.findall(pattern, q))
        return next(iter(values)) if len(values) == 1 else None

    q = re.sub(r"\b(?:freshers?|first[ -]years?)\b", "first-year", q)
    q = re.sub(r"\bseniors\b", "senior", q)
    cohort = unique(r"\b(first-year|senior)\b")
    sem = unique(r"\b(odd|even)\s+sem(?:ester)?\b")
    ay = unique(r"\b(20\d{2}-\d{2})\b")
    starts = re.search(r"\b(?:begin|begins|start|starts|commence|commencement)\b", q)
    ends = re.search(r"\b(?:finish|end|ends|closure|last day)\b", q)
    if not (cohort and sem and ay and bool(starts) != bool(ends)):
        return None
    if not re.search(r"\b(?:classes|class ?work)\b", q) or re.search(
        r"\b(?:exam\w*|registration|holidays?|attendance|fees?|except|only|why|if|and|or)\b",
        q,
    ):
        return None
    action = "start" if starts else "end"
    senior = cohort == "senior"
    start = action in ("begin", "start", "commencement")
    word = "commencement" if start else "closure"
    # Match both Classwork and Class Work.
    pattern = (
        rf"(?<![\d/-])(\d{{1,2}})\s+"
        rf"(?:(odd|even) sem(?:ester)?\s+)?"
        rf"{word} of class ?work\b"
    )
    # LOAD CALENDAR DOCUMENTS
    collection = COLLECTIONS["academic"]
    data = collection.get(
        where={"document_type": "calendar"}, include=["documents", "metadatas"]
    )
    hits = {}
    # DOCUMENT AND SEMESTER FILTERING
    for document, metadata in zip(data["documents"], data["metadatas"], strict=True):
        if not metadata:
            continue
        if metadata.get("academic_year") != ay:
            continue
        source = metadata.get("source", "")
        label = "senior" if senior else "first_year_" + sem
        if label not in source.lower():
            continue
        if not metadata.get("page"):
            continue
        semester_header = rf"years\s*\([^)]*\)" rf"\s*-\s*{sem} semester\b"
        if not re.search(semester_header, normalize_text(document)):
            continue
        # EXTRACT EXACT EVENT DATE
        # MULTILINE CALENDAR EXTRACTION
        lines = document.splitlines()
        if not start:
            for position in range(len(lines) - 1):
                current_line = normalize_text(lines[position])
                next_line = normalize_text(lines[position + 1])
                # Detect a closure event whose date
                # appears on the following PDF text line.
                closure_match = re.search(
                    r"closure of class ?work and " r"last date for sessional-?ii\s*$",
                    current_line,
                    re.IGNORECASE,
                )
                if not closure_match:
                    continue
                # Skip entries already containing
                # a directly associated date.
                if re.search(r"\b\d{1,2}\s+" r"closure of class ?work", current_line):
                    continue
                date_match = re.search(
                    r"(?<![\d/-])" r"(\d{1,2})\s+" r"attendance calculation\b",
                    next_line,
                    re.IGNORECASE,
                )
                if not date_match:
                    continue
                day = date_match.group(1)
                try:
                    date_text = f"{day} " f"{metadata['month']} " f"{metadata['year']}"
                    event_date = datetime.strptime(date_text, "%d %B %Y")
                except (KeyError, ValueError):
                    continue
                start_year = int(ay[:4])
                if event_date.year not in (start_year, start_year + 1):
                    continue
                hits[event_date] = metadata
                if SHOW_PERFORMANCE:
                    print("Multiline calendar event detected.")
                    print("Extracted date:", event_date.strftime("%d %B %Y"))
        # STANDARD SINGLE-LINE EXTRACTION
        for line in document.splitlines():
            normalized_line = normalize_text(line)
            matches = re.findall(pattern, normalized_line)
            for day, semester_tag in matches:
                if semester_tag and semester_tag != sem:
                    continue
                try:
                    date_text = f"{day} " f"{metadata['month']} " f"{metadata['year']}"
                    event_date = datetime.strptime(date_text, "%d %B %Y")
                except (KeyError, ValueError):
                    continue
                # Validate calendar year.
                start_year = int(ay[:4])
                if event_date.year not in (start_year, start_year + 1):
                    continue
                hits[event_date] = metadata
    # PREVENT UNVERIFIED OR CONFLICTING ANSWERS
    if not hits:
        if SHOW_PERFORMANCE:
            print("No exact calendar event found.")
        return VALIDATION_MESSAGE, []
    if len(hits) > 1:
        if SHOW_PERFORMANCE:
            print("Conflicting calendar dates detected.")
        return VALIDATION_MESSAGE, []
    # BUILD FINAL ANSWER
    event_date, metadata = next(iter(hits.items()))
    verb = "start" if start else "end"
    formatted_date = event_date.strftime("%d %B %Y")
    answer = (
        f"For {cohort} students ({ay}), "
        f"{sem} semester classes "
        f"{verb} on {formatted_date}."
    )
    sources = [
        {
            "source": clean_source_name(metadata["source"]),
            "page": metadata["page"],
            "document_type": "calendar",
            "section": (f"{metadata['month']} " f"{metadata['year']}"),
        }
    ]
    return answer, sources


# COMPLETE ADAPTIVE RAG PIPELINE
# SUPPLEMENTARY EXAMINATION EXTRACTION
