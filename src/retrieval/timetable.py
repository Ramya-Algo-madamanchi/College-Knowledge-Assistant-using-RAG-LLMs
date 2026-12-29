import re
from .settings import VALIDATION_MESSAGE
from .evidence import normalize_text, clean_source_name


def sessional_lookup(question, records):
    from datetime import datetime

    q = normalize_text(question).rstrip("?. ")
    named = re.fullmatch(
        r"(?:on (?:which|what) dates? (?:is|are)|when (?:is|are)) (?:the )?(.+?) (?:sessional )?exam(?:ination)?s?(?: scheduled)? in april 2026",
        q,
    )
    scope = r"(?:april 2026 cse|cse april 2026) sessional"
    code = re.fullmatch(r"when is ([a-z0-9]+)" r"(?: exam)?" r"(?: in april 2026)?", q)
    day = re.fullmatch(
        r"which (?:cse )?exams are scheduled on " r"(\d{2}-\d{2}-\d{4})", q
    )
    # QUESTION IDENTIFICATION
    if re.fullmatch(r"when do " + scope + r" exams (begin|start)", q):
        mode = "start"
    elif re.fullmatch(
        r"what is the last date listed in the " + scope + r" timetable", q
    ):
        mode = "end"
    elif re.fullmatch(r"when do " + scope + r" exams (end|finish)", q):
        mode = "end"
    elif q == (
        "which cse exams are scheduled on " "the first day of april 2026 sessionals"
    ):
        mode = "first"
    elif code and re.fullmatch(r"(?:\d{2})?[a-z]{2,6}\d{3,4}", code[1]):
        mode = "code"
    elif named:
        mode = "name"
    elif day and day[1].endswith("-04-2026"):
        mode = "day"
    else:
        return None
    # SELECT SUPPORTED TIMETABLE DOCUMENTS
    prefix = "cse_sessional_exam_timetable_april_2026_sem_"
    files = {prefix + "ii_viii.pdf", prefix + "iv_vi.pdf"}
    rows = set()
    # VALIDATE AND PARSE METADATA
    for metadata in records():
        if not metadata:
            continue
        if metadata.get("source") not in files:
            continue
        try:
            exam_date = datetime.strptime(
                metadata["exam_date"].strip(), "%d-%m-%Y"
            ).date()
            page = int(metadata["page"])
            course_code = metadata["course_code"].strip().upper()
            session = metadata["session"].strip().upper()
        except (KeyError, ValueError, TypeError, AttributeError):
            return VALIDATION_MESSAGE, []
        if (
            (exam_date.year, exam_date.month) != (2026, 4)
            or not course_code
            or page < 1
            or session not in ("FN", "AN")
        ):
            return VALIDATION_MESSAGE, []
        rows.add(
            (
                exam_date,
                session == "AN",
                course_code,
                metadata["source"],
                page,
                str(metadata.get("course") or ""),
            )
        )
    # Check that both expected documents are available.
    available_files = {row[3] for row in rows}
    if available_files != files:
        return VALIDATION_MESSAGE, []
    rows = sorted(rows)
    # COURSE-SPECIFIC LOOKUP
    if mode == "code":
        requested_code = code[1].upper()
        rows = [row for row in rows if row[2] == requested_code]
    # DATE-SPECIFIC LOOKUP
    elif mode == "name":

        def key_name(text):
            return re.sub(r"[^a-z0-9]+", "", text.casefold())

        needle = key_name(named[1])
        rows = [
            r for r in rows if needle and needle in (key_name(r[5]), key_name(r[2]))
        ]
        if not rows:
            return None
    elif mode == "day":
        requested_date = day[1]
        rows = [row for row in rows if row[0].strftime("%d-%m-%Y") == requested_date]
    # FIRST OR LAST EXAMINATION DATE
    else:
        if mode == "end":
            target = rows[-1][0]
        else:
            target = rows[0][0]
        rows = [row for row in rows if row[0] == target]
    if not rows:
        return (
            "No matching entry was found in the " "April 2026 CSE sessional timetables."
        ), []
    # BUILD VERIFIED SOURCE REFERENCES
    sources = []
    source_ids = {}
    lines = []
    for exam_date, afternoon, course_code, source, page, course_name in rows:
        key = (source, page)
        if key not in source_ids:
            source_ids[key] = len(sources) + 1
            sources.append(
                {
                    "source": clean_source_name(source),
                    "page": page,
                    "document_type": "timetable",
                    "section": "Sessional Examination",
                }
            )
        session = "AN" if afternoon else "FN"
        lines.append(
            f"- **{course_code}** "
            f"{course_name} — "
            f"{exam_date:%d-%m-%Y} "
            f"({session}) "
            f"[Source {source_ids[key]}]"
        )
    # GENERATE FINAL STRUCTURED ANSWER
    if mode in ("start", "end"):
        verb = "begin" if mode == "start" else "end"
        answer = (
            f"The April 2026 CSE sessional "
            f"examinations {verb} on "
            f"{target:%d %B %Y}."
        )
        return answer, sources
    if mode == "name":
        heading = "Matching entries in the April 2026 CSE sessional timetables"
    elif mode == "code":
        heading = (
            f"Examination schedule for "
            f"**{requested_code}** "
            f"in the April 2026 CSE "
            f"sessional timetables:"
        )
    elif mode == "first":
        heading = f"Examinations scheduled on " f"the first day, {target:%d %B %Y}:"
    else:
        heading = f"Examinations scheduled on " f"{requested_date}:"
    answer = heading + "\n\n" + "\n".join(lines)
    return answer, sources


# TIMETABLE DATABASE ACCESS
def get_timetable_records():
    from .retriever import COLLECTIONS

    collection = COLLECTIONS["timetable"]
    result = collection.get(include=["metadatas"])
    return result.get("metadatas") or []


# COMPLETE RAG PIPELINE
# STRUCTURED ACADEMIC CALENDAR EXTRACTION
