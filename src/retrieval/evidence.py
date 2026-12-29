import re, json
from .settings import DEBUG


def normalize_text(text):
    text = str(text).casefold()
    text = text.replace("\u00a0", " ")
    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = text.replace("“", '"')
    text = text.replace("”", '"')
    text = text.replace("’", "'")
    return " ".join(text.split())


def clean_source_name(source):
    if not source:
        return "Unknown source"
    filename = str(source).replace("\\", "/").split("/")[-1]
    filename = re.sub(r"(\.pdf)+$", "", filename, flags=re.IGNORECASE)
    filename = re.sub(r"(20\d{2})_(\d{2})(?!\d)", r"\1-\2", filename)
    filename = filename.replace("_", " ")
    replacements = {
        "btech": "B.Tech",
        "cse": "CSE",
        "aiml": "AI & ML",
        "iml": "IML",
        "aids": "AI & DS",
        "gitam": "GITAM",
        "r24ug": "R24UG",
        "faqs": "FAQs",
        "ug": "UG",
        "pg": "PG",
        "ii": "II",
        "iii": "III",
        "iv": "IV",
        "vi": "VI",
        "vii": "VII",
        "viii": "VIII",
    }
    formatted_words = [
        replacements.get(word.lower(), word.title()) for word in filename.split()
    ]
    return " ".join(formatted_words)


def parse_response(response):
    content = response.content
    if not isinstance(content, str):
        raise ValueError("Unexpected model response format.")
    content = content.strip()
    if "</think>" in content.lower():
        content = re.split(r"</think>", content, flags=re.IGNORECASE)[-1].strip()
    content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
    content = re.sub(r"\s*```$", "", content)
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    answer = data.get("answer")
    evidence = data.get("evidence")
    if not isinstance(answer, str):
        raise ValueError("Answer must be a string.")
    if not isinstance(evidence, list):
        raise ValueError("Evidence must be a list.")
    return answer.strip(), evidence


def validate_answer_quality(answer):
    if not isinstance(answer, str):
        return False
    answer = answer.strip()
    if not answer:
        return False
    if not any(character.isalnum() for character in answer):
        return False
    return True


def quote_matches(quote, document):
    normalized_quote = normalize_text(quote)
    normalized_document = normalize_text(document)
    normalized_quote = normalized_quote.rstrip(".,;:!?").strip()
    if not normalized_quote:
        return False
    if not any(character.isalnum() for character in normalized_quote):
        return False
    pattern = r"(?<!\w)" + re.escape(normalized_quote) + r"(?!\w)"
    return bool(re.search(pattern, normalized_document))


def validate_evidence(evidence, documents, metadatas):
    valid_sources = []
    verified_quotes = []
    seen_sources = set()
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("Invalid evidence format.")
        source_id = item.get("source_id")
        quote = item.get("quote", "")
        if isinstance(source_id, str) and source_id.isdecimal():
            source_id = int(source_id)
        if type(source_id) is not int:
            raise ValueError("Source ID must be an integer.")
        if not 1 <= source_id <= len(documents):
            raise ValueError("Invalid source ID.")
        index = source_id - 1
        if index >= len(metadatas):
            raise ValueError("Missing source metadata.")
        document = documents[index]
        metadata = metadatas[index] or {}
        if not isinstance(quote, str):
            raise ValueError("Evidence must contain text.")
        if len(quote.strip()) < 5:
            raise ValueError("Supporting quotation is too short.")
        if not quote_matches(quote, document):
            raise ValueError(f"Quotation does not match " f"source {source_id}.")
        verified_quotes.append({"quote": quote, "metadata": metadata})
        original_source = metadata.get("source", "Unknown source")
        page = metadata.get("page", "Unknown")
        source_key = (str(original_source).replace("\\", "/").lower(), str(page))
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        valid_sources.append(
            {
                "source": clean_source_name(original_source),
                "page": page,
                "section": metadata.get("section", ""),
                "document_type": metadata.get("document_type", "general"),
            }
        )
    return valid_sources, verified_quotes


def extract_numbers(text):
    text = str(text)
    text = re.sub(r"(?m)^[ \t]*\d+[.)][ \t]+", "", text)
    text = re.sub(r"(?<=\d)\s+%", "%", text)
    numbers = re.findall(r"\d+(?:\.\d+)?%?", text)
    normalized_numbers = set()
    for number in numbers:
        if number.isdigit():
            normalized_numbers.add(str(int(number)))
        else:
            normalized_numbers.add(number)
    return normalized_numbers


def validate_numbers(answer, verified_quotes, question_type):
    answer_numbers = extract_numbers(answer)
    if not answer_numbers:
        return True
    evidence_numbers = set()
    for item in verified_quotes:
        quote = item["quote"]
        metadata = item["metadata"]
        evidence_numbers.update(extract_numbers(quote))
        if question_type == "calendar":
            evidence_numbers.update(extract_numbers(metadata.get("year", "")))
    unsupported_numbers = answer_numbers - evidence_numbers
    if unsupported_numbers:
        if DEBUG:
            print("\nUnsupported numerical values:", unsupported_numbers)
        return False
    return True


def format_answer(answer, question):
    answer = answer.strip()
    q = normalize_text(question)
    numeric_match = re.fullmatch(
        r"(\d+(?:\.\d+)?)" r"(?:\s*credits?)?\.?", answer, flags=re.IGNORECASE
    )
    if numeric_match:
        value = numeric_match.group(1)
        if "track" in q and "credit" in q:
            return f"The track programme core requires {value} credits."
        if "programme core" in q and "credit" in q:
            return f"The required number of programme " f"core credits is {value}."
        if "credit" in q and "how many" in q:
            return f"The required number of credits " f"is {value}."
        if "cgpa" in q and "minimum" in q:
            return f"The minimum required CGPA " f"is {value}."
    return answer
