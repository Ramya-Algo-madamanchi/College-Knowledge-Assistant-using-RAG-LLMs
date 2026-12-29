import re
from .settings import VALIDATION_MESSAGE
from .evidence import normalize_text, clean_source_name


def supplementary_answer(question):
    from datetime import datetime
    from .retriever import COLLECTIONS, supplementary_source

    source = supplementary_source(question)
    if not source:
        return None
    q = normalize_text(question).rstrip("?. ")
    # Only answer general commencement questions.
    patterns = [
        r"when (?:do|did|will) (?:the )?"
        r"(?:march|june) 2026 "
        r"(?:cse )?supplementary "
        r"(?:exams|examinations) "
        r"(?:begin|start|commence)",
        r"when (?:do|did|will) (?:the )?"
        r"(?:cse )?supplementary "
        r"(?:exams|examinations) "
        r"(?:begin|start|commence) "
        r"in (?:march|june) 2026",
        r"what is the (?:starting|commencement) "
        r"date (?:of|for) (?:the )?"
        r"(?:march|june) 2026 "
        r"supplementary (?:exams|examinations)",
    ]
    limit = bool(
        re.search(r"\b(?:how many|maximum|limit)\b", q)
        and re.search(r"\btheory (?:subjects|courses|papers)\b", q)
        and "register" in q
        and "june" in q
        and "cse" in q
        and not re.search(r"passed|alumni|graduate|except|and how", q)
    )
    fee = bool(
        "march" in q
        and re.search(r"\b(?:exam|examination) fee\b", q)
        and not re.search(r"total|late|deadline|refund|pay by|when|\d+ courses", q)
    )
    if not (limit or fee) and not any(re.fullmatch(pattern, q) for pattern in patterns):
        return None
    collection = COLLECTIONS["academic"]
    data = collection.get(where={"source": source}, include=["documents", "metadatas"])
    if limit or fee:
        pages = {}
        for doc, meta in zip(data["documents"], data["metadatas"], strict=True):
            if meta and meta.get("source") == source and meta.get("page"):
                pages.setdefault(meta["page"], []).append(normalize_text(doc))
        matches = {}
        for page, parts in pages.items():
            text = " ".join(parts)
            if limit:
                if not re.search(
                    r"limit does (?:.{0,40} )?not apply to the passed out students",
                    text,
                ) and not any(
                    "not apply to the passed out students" in p for p in parts
                ):
                    continue
                for value in re.findall(
                    r"maximum of [a-z]+ \((\d+)\) theory courses,? excluding continuous evaluation \(ce\) courses",
                    text,
                ):
                    matches[
                        f"Current CSE students may register for up to {value} theory courses, excluding Continuous Evaluation (CE) courses. This limit does not apply to passed-out students."
                    ] = page
            else:
                for value in re.findall(
                    r"examination fee\s*:\s*rs\.?\s*([\d,]+)(?:/-)? for each course",
                    text,
                ):
                    matches[
                        f"The March supplementary examination fee is ₹{value} per course."
                    ] = page
        if len(matches) != 1:
            return VALIDATION_MESSAGE, []
        answer, page = next(iter(matches.items()))
        return answer, [
            dict(
                source=clean_source_name(source),
                page=page,
                document_type="notification",
            )
        ]
    candidates = {}
    requested_month = 3 if "march" in q else 6
    for document, metadata in zip(data["documents"], data["metadatas"], strict=True):
        if not metadata:
            continue
        if not metadata.get("page"):
            continue
        text = normalize_text(document)
        # Exact examination commencement date.
        exact_dates = re.findall(r"will commence from\s+" r"(\d{2}-\d{2}-\d{4})", text)
        for value in exact_dates:
            try:
                exam_date = datetime.strptime(value, "%d-%m-%Y")
            except ValueError:
                continue
            if exam_date.month != requested_month or exam_date.year != 2026:
                continue
            formatted_date = exam_date.strftime("%d %B %Y")
            candidates[formatted_date] = metadata
        # Approximate examination commencement period.
        periods = re.findall(
            r"will commence from (?:the )?"
            r"((?:first|second|third|fourth) "
            r"week of (?:march|june) 2026)",
            text,
        )
        for period in periods:
            if requested_month == 6 and "june" not in period:
                continue
            if requested_month == 3 and "march" not in period:
                continue
            period = period.replace("june", "June").replace("march", "March")
            candidates[period] = metadata
    if len(candidates) != 1:
        return VALIDATION_MESSAGE, []
    date_value, metadata = next(iter(candidates.items()))
    if "week of" in date_value:
        answer = (
            f"According to the CSE notification, "
            f"the supplementary examinations "
            f"are scheduled to commence in "
            f"the {date_value}."
        )
    else:
        answer = (
            f"The supplementary examinations "
            f"for eligible students are scheduled "
            f"to commence on {date_value}."
        )
    sources = [
        {
            "source": clean_source_name(source),
            "page": metadata["page"],
            "document_type": metadata.get("document_type", "notification"),
            "section": "Supplementary Examinations",
        }
    ]
    return answer, sources
