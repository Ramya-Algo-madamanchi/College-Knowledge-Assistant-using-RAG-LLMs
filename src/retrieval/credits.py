import re
from .settings import VALIDATION_MESSAGE, SHOW_PERFORMANCE
from .evidence import normalize_text
from .evidence import validate_evidence, validate_numbers


def extract_direct_answer(question, documents, metadatas, question_type):
    q = normalize_text(question)
    candidates = []
    # IDENTIFY SUPPORTED QUESTION PATTERNS
    # CATEGORY CREDIT EXTRACTION
    category = re.search(
        r"\b(open electives?|university core|"
        r"faculty core|programme electives?|"
        r"programme core) credits?\b",
        q,
    )
    year = re.search(r"\b20\d{2}-\d{2}\b", q)
    programme = re.search(r"\bcse (aiml|ai and ml|ai & ml|iml)\b", q)
    simple = re.fullmatch(
        r"(?:how many|what are the) "
        r"(?:open electives?|university core|"
        r"faculty core|programme electives?|"
        r"programme core) credits?"
        r" (?:does|for|are required for) "
        r"b\.?tech cse "
        r"(?:aiml|ai and ml|ai & ml|iml) "
        r"20\d{2}-\d{2}(?: require)?\??",
        q,
    )
    if question_type == "syllabus" and simple and category and year and programme:
        label = category.group(1).rstrip("s")
        category_codes = {
            "open elective": "OE",
            "university core": "UC",
            "faculty core": "FC",
            "programme elective": "PE",
            "programme core": "PC",
        }
        code = category_codes[label]
        branch = "iml" if programme.group(1) == "iml" else "aiml"
        pattern = rf"\b{label}s?\s*" rf"\({code}\)\s+" rf"(\d+)\b(?![.%])"
        hits = {}
        for index, (document, metadata) in enumerate(
            zip(documents, metadatas), start=1
        ):
            metadata = metadata or {}
            source = str(metadata.get("source", "")).lower()
            if metadata.get("document_type") != "syllabus":
                continue
            if metadata.get("academic_year") != year.group():
                continue
            if f"cse_{branch}_" not in source:
                continue
            normalized_document = normalize_text(document)
            matches = re.finditer(pattern, normalized_document, re.IGNORECASE)
            for match in matches:
                value = match.group(1)
                hits.setdefault(value, {"source_id": index, "quote": match.group()})
        # Conflicting numerical evidence
        if len(hits) > 1:
            return VALIDATION_MESSAGE, []
        # Validate extracted credits
        if hits:
            value, evidence = next(iter(hits.items()))
            answer = f"The programme requires " f"{value} {label} credits."
            try:
                sources, quotes = validate_evidence([evidence], documents, metadatas)
                if sources and validate_numbers(answer, quotes, question_type):
                    return answer, sources
            except (ValueError, TypeError):
                return None
        return None
    degree_credit_question = re.fullmatch(
        r"how many credits are required "
        r"to complete (?:the )?b\.?tech"
        r"(?: programme| program| degree)?\??",
        q,
    )
    cgpa_question = re.fullmatch(
        r"what is the minimum cgpa required "
        r"to (?:obtain|complete) (?:a |the )?"
        r"b\.?tech degree\??",
        q,
    )
    programme_core_question = re.fullmatch(
        r"how many programme core credits "
        r"are required for b\.?tech cse "
        r"(?:ai and ml|ai & ml|aiml) "
        r"(\d{4}-\d{2})\??",
        q,
    )
    if re.fullmatch(
        r"how many credits (?:should|must|do) (?:i|we) (?:need to )?(?:earn |obtain )?to graduate (?:from|in) (?:a )?b\.?tech\??",
        q,
    ):
        degree_credit_question = True
    if not any([degree_credit_question, cgpa_question, programme_core_question]):
        return None
    # SEARCH RETRIEVED DOCUMENTS
    for index, (document, metadata) in enumerate(
        zip(documents, metadatas, strict=True), start=1
    ):
        metadata = metadata or {}
        doc_type = normalize_text(metadata.get("document_type", ""))
        source = normalize_text(metadata.get("source", ""))
        academic_year = normalize_text(metadata.get("academic_year", ""))
        pattern = None
        answer_type = None
        # A. TOTAL B.TECH CREDITS
        if (
            degree_credit_question
            and question_type == "regulation"
            and doc_type == "regulation"
        ):
            pattern = (
                r"(\d{2,3})\s+credits\s+for\s+a\s+"
                r"four[-\s]year\s+undergraduate\s+"
                r"programme"
            )
            answer_type = "degree_credits"
        # B. MINIMUM DEGREE CGPA
        elif (
            cgpa_question
            and question_type == "regulation"
            and doc_type == "regulation"
            and re.search(r"degree requirements", document, re.IGNORECASE)
        ):
            pattern = r"minimum\s+CGPA\s+of\s+" r"(\d+(?:\.\d+)?)" r"(?![\d.]\d)"
            answer_type = "minimum_cgpa"
        # C. AIML PROGRAMME CORE CREDITS
        elif (
            programme_core_question
            and question_type == "syllabus"
            and doc_type == "syllabus"
            and "aiml" in source
        ):
            requested_year = programme_core_question.group(1)
            if requested_year != academic_year:
                continue
            pattern = r"Programme\s+Core\s*" r"\(PC\)\s+(\d{1,3})\b"
            answer_type = "programme_core"
        if not pattern:
            continue
        # Check all matching values in each document.
        matches = re.finditer(pattern, document, re.IGNORECASE)
        for match in matches:
            value = match.group(1)
            if answer_type == "degree_credits":
                answer = (
                    f"A minimum of {value} credits "
                    f"is required to complete the "
                    f"four-year B.Tech programme."
                )
            elif answer_type == "minimum_cgpa":
                answer = (
                    f"The minimum CGPA required "
                    f"to obtain a B.Tech degree "
                    f"is {value}."
                )
            elif answer_type == "programme_core":
                answer = (
                    f"The required number of programme " f"core credits is {value}."
                )
            else:
                continue
            candidates.append(
                {
                    "answer": answer,
                    "value": value,
                    "evidence": {"source_id": index, "quote": match.group(0)},
                }
            )
    # NO DIRECT ANSWER AVAILABLE
    if not candidates:
        return None
    # CONFLICT DETECTION
    unique_values = {item["value"] for item in candidates}
    if len(unique_values) != 1:
        if SHOW_PERFORMANCE:
            print("\nConflicting direct evidence detected.")
        return VALIDATION_MESSAGE, []
    # DIRECT ANSWER VALIDATION
    selected = candidates[0]
    try:
        sources, verified_quotes = validate_evidence(
            [selected["evidence"]], documents, metadatas
        )
        if not sources:
            return None
        if not validate_numbers(selected["answer"], verified_quotes, question_type):
            return None
        return selected["answer"], sources
    except (ValueError, TypeError):
        return None


# STRUCTURED TIMETABLE ANSWERING
