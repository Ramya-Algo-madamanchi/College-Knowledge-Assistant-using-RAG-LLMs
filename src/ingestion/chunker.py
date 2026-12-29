import re
import json
import hashlib
import pdfplumber
import pymupdf

from pathlib import Path
from collections import Counter, defaultdict

from sentence_transformers import SentenceTransformer

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from .pdf_loader import (
    load_all_pdfs,
    DATA_DIR
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROCESSED_DIR = Path(DATA_DIR).parent / "Processed"

CHUNKS_FILE = PROCESSED_DIR / "chunks.json"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


CHUNK_CONFIG = {

    "regulation": {
        "size": 1000,
        "overlap": 150
    },

    "syllabus": {
        "size": 1000,
        "overlap": 150
    },

    "notification": {
        "size": 800,
        "overlap": 100
    },

    "registration": {
        "size": 800,
        "overlap": 100
    },

    "examination": {
        "size": 800,
        "overlap": 100
    },

    "code_of_conduct": {
        "size": 900,
        "overlap": 120
    },

    "newsletter": {
        "size": 800,
        "overlap": 100
    },

    "general": {
        "size": 900,
        "overlap": 120
    }
}


# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    return " ".join(
        text.lower().split()
    )


# ============================================================
# 3. GENERATE UNIQUE CHUNK ID
# ============================================================

def generate_chunk_id(text, metadata):

    content = (
        f"{metadata.get('source', '')}|"
        f"{metadata.get('page', '')}|"
        f"{metadata.get('month', '')}|"
        f"{metadata.get('year', '')}|"
        f"{normalize_text(text)}"
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# ============================================================
# 4. RECURSIVE TEXT SPLITTING
# ============================================================

def recursive_split(text, document_type):

    config = CHUNK_CONFIG.get(
        document_type,
        CHUNK_CONFIG["general"]
    )

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=config["size"],

        chunk_overlap=config["overlap"],

        length_function=len,

        separators=[
            "\n\n",
            "\n",
            ". ",
            "; ",
            " ",
            ""
        ]
    )

    return splitter.split_text(text)


# ============================================================
# 5. SECTION-BASED SPLITTING
# ============================================================

def split_into_sections(text):

    pattern = re.compile(
        r"(?m)^[ \t]*"
        r"(\d{1,2}(?:\.\d{1,2})+\.?)"
        r"[ \t]+(?=[A-Za-z])"
    )

    matches = list(pattern.finditer(text))

    if not matches:

        return [("", text)]

    sections = []

    introduction = text[
        :matches[0].start()
    ].strip()

    if introduction:

        sections.append(
            ("", introduction)
        )

    for index, match in enumerate(matches):

        start = match.start()

        if index + 1 < len(matches):

            end = matches[index + 1].start()

        else:

            end = len(text)

        section_text = text[start:end].strip()

        section_number = match.group(1).rstrip(".")

        if section_text:

            sections.append(
                (section_number, section_text)
            )

    return sections


# ============================================================
# 6. ACADEMIC DOCUMENT CHUNKING
# ============================================================

def chunk_academic_document(document):

    text = document["text"]

    metadata = document["metadata"].copy()

    document_type = metadata.get(
        "document_type",
        "general"
    )

    chunks = []

    section_types = {
        "regulation",
        "syllabus",
        "code_of_conduct"
    }

    if document_type in section_types:

        sections = split_into_sections(text)

    else:

        sections = [("", text)]

    for section_number, section_text in sections:

        split_texts = recursive_split(
            section_text,
            document_type
        )

        for chunk_text in split_texts:

            chunk_text = chunk_text.strip()

            if not chunk_text:
                continue

            chunk_metadata = metadata.copy()

            chunk_metadata["section"] = (
                section_number
            )

            chunk_metadata["chunk_type"] = (
                "section"
                if section_number
                else "recursive"
            )

            chunks.append({

                "text": chunk_text,

                "metadata": chunk_metadata
            })

    return chunks


# ============================================================
# 7. CALENDAR MONTH DETECTION
# ============================================================

MONTH_PATTERN = re.compile(

    r"(?im)^[ \t]*"

    r"(January|February|March|April|May|June|"
    r"July|August|September|October|November|December)"

    r"[ \t]+(\d{4})"

    r"[ \t]+Date[ \t]+"

    r"(?:Description|Events?)"
)


# ============================================================
# 8. CALENDAR PAGE CHUNKING
# ============================================================

def chunk_calendar_page(text, metadata):

    chunks = []

    matches = list(
        MONTH_PATTERN.finditer(text)
    )

    # Fallback for unidentified calendar layouts

    if not matches:

        fallback_metadata = metadata.copy()

        fallback_metadata["chunk_type"] = (
            "calendar_fallback"
        )

        return [

            {
                "text": chunk_text,
                "metadata": fallback_metadata.copy()
            }

            for chunk_text in recursive_split(
                text,
                "general"
            )
        ]

    # Preserve calendar heading information

    header = text[:matches[0].start()].strip()

    header = re.sub(
        r"[ \t]+",
        " ",
        header
    )

    for index, match in enumerate(matches):

        month = match.group(1).title()

        year = match.group(2)

        start = match.start()

        if index + 1 < len(matches):

            end = matches[index + 1].start()

        else:

            end = len(text)

        month_text = text[start:end].strip()

        if not month_text:
            continue

        calendar_metadata = metadata.copy()

        calendar_metadata.update({

            "month": month,

            "year": year,

            "chunk_type": "calendar_month"
        })

        academic_year = metadata.get(
            "academic_year",
            "Unknown"
        )

        calendar_text = (

            "Academic Calendar\n"

            f"Academic Year: {academic_year}\n"

            f"Month: {month} {year}\n"

            f"{header}\n\n"

            f"{month_text}"
        )

        chunks.append({

            "text": calendar_text,

            "metadata": calendar_metadata
        })

    return chunks


# ============================================================
# 9. CALENDAR PDF PROCESSING
# ============================================================

def chunk_calendar_pdf(pdf_path, documents):

    chunks = []

    pages_by_number = {

        doc["metadata"]["page"]: doc

        for doc in documents
    }

    with pdfplumber.open(pdf_path) as pdf:

        for page_number, page in enumerate(
            pdf.pages,
            start=1
        ):

            document = pages_by_number.get(
                page_number
            )

            if not document:
                continue

            metadata = document["metadata"].copy()

            try:

                layout_text = page.extract_text(
                    layout=True
                )

            except Exception as error:

                print(
                    f"Calendar extraction error "
                    f"on page {page_number}: {error}"
                )

                layout_text = ""

            text = layout_text or document["text"]

            page_chunks = chunk_calendar_page(
                text,
                metadata
            )

            chunks.extend(page_chunks)

            if hasattr(page, "close"):

                page.close()

    return chunks


# ============================================================
# 10. REPAIR MERGED TIMETABLE CELLS
# ============================================================

def extract_table_rows(table, pdf_page):

    active_cells = {}

    rows = table.extract()

    original_words = None

    for row_info, raw_row in zip(
        table.rows,
        rows
    ):

        if not raw_row:
            continue

        cells = [

            " ".join(str(cell).split())

            if cell is not None else ""

            for cell in raw_row
        ]

        if len(cells) not in (4, 5):

            yield cells

            continue

        course_index = len(cells) - 4

        title_index = len(cells) - 3

        # Recover vertically merged course cells

        for index in (course_index, title_index):

            box = row_info.cells[index]

            if box is not None:

                active_cells[index] = (
                    cells[index],
                    box[3]
                )

            elif index in active_cells:

                previous_value, bottom = (
                    active_cells[index]
                )

                if bottom >= row_info.bbox[3] - 0.1:

                    cells[index] = previous_value

        # Correct split registration identifiers
        # only when confirmed by original PDF text

        if len(cells) == 5:

            match = re.fullmatch(
                r"(\d)\s+([A-Z]{2,6}\d{3,4})",
                cells[1]
            )

            if match:

                candidate_id = (
                    cells[0] + match.group(1)
                )

                candidate_course = match.group(2)

                top = row_info.bbox[1]

                bottom = row_info.bbox[3]

                if original_words is None:

                    original_words = (
                        pdf_page.get_text("words")
                    )

                row_words = [

                    word[4]

                    for word in original_words

                    if top < (
                        word[1] + word[3]
                    ) / 2 < bottom
                ]

                if (
                    candidate_id in row_words
                    and candidate_course in row_words
                ):

                    cells[0] = candidate_id

                    cells[1] = candidate_course

        yield cells


# ============================================================
# 11. TIMETABLE ROW PARSING
# ============================================================

def parse_timetable_row(row, metadata):

    if not row:
        return None

    cells = [

        " ".join(str(cell).split())

        if cell is not None else ""

        for cell in row
    ]

    # Student-specific timetable

    if len(cells) == 5:

        (
            registration_no,
            course_code,
            course_name,
            exam_date,
            session
        ) = cells

        timetable_type = "student_timetable"

        if not re.fullmatch(
            r"(?:\d{10}|[A-Za-z0-9]{15})",
            registration_no
        ):

            return None

    # General timetable

    elif len(cells) == 4:

        (
            course_code,
            course_name,
            exam_date,
            session
        ) = cells

        registration_no = ""

        timetable_type = "general_timetable"

    else:

        return None

    # Validate course code

    course_code = course_code.upper()

    if not re.fullmatch(
        r"(?:\d{2})?[A-Z]{2,6}\d{3,4}",
        course_code
    ):

        return None

    # Validate examination date

    if not re.fullmatch(
        r"\d{2}[-/]\d{2}[-/]\d{4}",
        exam_date
    ):

        return None

    # Validate session

    session = session.upper()

    if session not in {"AN", "FN"}:

        return None

    if not course_name:

        return None

    row_metadata = metadata.copy()

    row_metadata.update({

        "document_type": "timetable",

        "chunk_type": "timetable_record",

        "timetable_type": timetable_type,

        "course_code": course_code,

        "course": course_name,

        "exam_date": exam_date,

        "session": session
    })

    lines = [

        "Examination Timetable",

        f"Course Code: {course_code}",

        f"Course: {course_name}",

        f"Exam Date: {exam_date}",

        f"Session: {session}"
    ]

    if registration_no:

        row_metadata["registration_no"] = (
            registration_no
        )

        lines.insert(
            1,
            f"Registration Number: {registration_no}"
        )

    return {

        "text": "\n".join(lines),

        "metadata": row_metadata
    }


# ============================================================
# 12. TIMETABLE PDF PROCESSING
# ============================================================

def chunk_timetable_pdf(pdf_path, documents):

    chunks = []

    pages_by_number = {

        doc["metadata"]["page"]: doc

        for doc in documents
    }

    table_pages = 0

    fallback_pages = 0

    skipped_rows = 0

    print(f"\nProcessing timetable: {pdf_path.name}")

    with (
        pdfplumber.open(pdf_path) as pdf,
        pymupdf.open(pdf_path) as original_pdf
    ):

        for page_number, page in enumerate(
            pdf.pages,
            start=1
        ):

            # Show progress for large PDF files

            if page_number % 25 == 0:

                print(
                    f"Processing page "
                    f"{page_number}/{len(pdf.pages)}"
                )

            document = pages_by_number.get(
                page_number
            )

            if not document:
                continue

            metadata = document["metadata"].copy()

            page_records = []

            # Structured extraction for digital PDFs

            if metadata.get(
                "extraction_method"
            ) != "ocr":

                try:

                    tables = page.find_tables()

                    original_page = original_pdf[
                        page_number - 1
                    ]

                    for table in tables:

                        for row in extract_table_rows(
                            table,
                            original_page
                        ):

                            record = parse_timetable_row(
                                row,
                                metadata
                            )

                            if record:

                                page_records.append(
                                    record
                                )

                            else:

                                row_text = " ".join(row)

                                if re.search(
                                    r"\d{2}[-/]\d{2}[-/]\d{4}",
                                    row_text
                                ):

                                    skipped_rows += 1

                                    print(
                                        "Unparsed dated row "
                                        f"on page {page_number}"
                                    )

                except Exception as error:

                    print(
                        f"Table extraction error "
                        f"on page {page_number}: "
                        f"{error}"
                    )

                    # Preserve page text when parsing fails

                    page_records = []

            # Add structured timetable records

            if page_records:

                chunks.extend(page_records)

                table_pages += 1

            else:

                # Fallback for scanned timetable PDFs

                fallback_pages += 1

                split_texts = recursive_split(
                    document["text"],
                    "general"
                )

                for chunk_text in split_texts:

                    fallback_metadata = metadata.copy()

                    fallback_metadata["chunk_type"] = (
                        "timetable_fallback"
                    )

                    chunks.append({

                        "text": chunk_text,

                        "metadata": fallback_metadata
                    })

            if hasattr(page, "close"):

                page.close()

    print(f"Structured table pages: {table_pages}")

    print(f"Fallback pages: {fallback_pages}")

    print(f"Unparsed dated rows: {skipped_rows}")

    print(f"Timetable chunks: {len(chunks)}")

    return chunks


# ============================================================
# 13. LOW-QUALITY CHUNK FILTERING
# ============================================================

def filter_low_quality_chunks(chunks):

    filtered_chunks = []

    removed_count = 0

    for chunk in chunks:

        text = chunk["text"].strip()

        metadata = chunk["metadata"]

        chunk_type = metadata.get(
            "chunk_type",
            ""
        )

        # Preserve structured timetable records

        if chunk_type == "timetable_record":

            filtered_chunks.append(chunk)

            continue

        # Remove empty chunks

        if not text:

            removed_count += 1

            continue

        # Remove isolated page numbers

        if re.fullmatch(r"\d{1,4}", text):

            removed_count += 1

            continue

        # Remove punctuation-only chunks

        if not any(
            char.isalnum()
            for char in text
        ):

            removed_count += 1

            continue

        # Remove isolated single characters

        if len(text) == 1:

            removed_count += 1

            continue

        # Remove likely table-of-contents entries

        if (
            metadata.get("document_type") == "regulation"
            and metadata.get("section")
            and len(text) < 180
            and re.fullmatch(
                r"\d+(?:\.\d+)+\.?\s+"
                r"[A-Za-z][^\n]*\s+\d{1,3}",
                text
            )
        ):

            removed_count += 1

            continue

        filtered_chunks.append(chunk)

    print(
        f"Low-quality chunks removed: "
        f"{removed_count}"
    )

    return filtered_chunks


# ============================================================
# 14. TOKEN-AWARE CHUNK SPLITTING
# ============================================================

def validate_and_split_tokens(chunks):

    print("\nLoading embedding tokenizer...")

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    tokenizer = model.tokenizer

    max_tokens = model.max_seq_length

    special_tokens = (
        tokenizer.num_special_tokens_to_add(
            pair=False
        )
    )

    token_budget = max_tokens - special_tokens

    token_overlap = 30

    if token_budget <= token_overlap:

        raise ValueError(
            "Invalid token budget."
        )

    final_chunks = []

    oversized_count = 0

    maximum_before = 0

    maximum_after = 0

    oversized_types = Counter()

    print(
        f"Embedding model token limit: {max_tokens}"
    )

    for index, chunk in enumerate(chunks, start=1):

        if index % 2000 == 0:

            print(
                f"Validating chunk "
                f"{index}/{len(chunks)}"
            )

        text = chunk["text"]

        metadata = chunk["metadata"].copy()

        tokens = tokenizer.encode(

            text,

            add_special_tokens=False,

            truncation=False,

            verbose=False
        )

        token_count = len(tokens) + special_tokens

        maximum_before = max(
            maximum_before,
            token_count
        )

        # Preserve chunks within token limit

        if token_count <= max_tokens:

            metadata["token_count"] = token_count

            metadata["chunk_length"] = len(text)

            final_chunks.append({

                "text": text,

                "metadata": metadata
            })

            maximum_after = max(
                maximum_after,
                token_count
            )

            continue

        # Split oversized chunks

        oversized_count += 1

        document_type = metadata.get(
            "document_type",
            "general"
        )

        oversized_types[document_type] += 1

        # Keep month information in calendar chunks

        prefix = ""

        if document_type == "calendar":

            month = metadata.get("month", "")

            year = metadata.get("year", "")

            academic_year = metadata.get(
                "academic_year",
                ""
            )

            prefix = (
                "Academic Calendar\n"
                f"Academic Year: {academic_year}\n"
                f"Month: {month} {year}\n"
            )

        prefix_tokens = tokenizer.encode(

            prefix,

            add_special_tokens=False,

            verbose=False
        )

        available_tokens = (
            token_budget - len(prefix_tokens) - 4
        )

        if available_tokens <= token_overlap:

            raise ValueError(
                "Insufficient token space for prefix."
            )

        # Use original character offsets to preserve
        # dates, punctuation and original capitalization

        encoded = tokenizer(

            text,

            add_special_tokens=False,

            truncation=False,

            return_offsets_mapping=True,

            verbose=False
        )

        offsets = encoded["offset_mapping"]

        start = 0

        part_number = 1

        while start < len(offsets):

            end = min(
                start + available_tokens,
                len(offsets)
            )

            char_start = offsets[start][0]

            char_end = offsets[end - 1][1]

            piece = text[
                char_start:char_end
            ].strip()

            final_text = prefix + piece

            final_count = len(

                tokenizer.encode(

                    final_text,

                    add_special_tokens=True,

                    truncation=False,

                    verbose=False
                )
            )

            # Ensure each split fits the model

            while (
                final_count > max_tokens
                and end > start + 1
            ):

                end -= 1

                char_end = offsets[end - 1][1]

                piece = text[
                    char_start:char_end
                ].strip()

                final_text = prefix + piece

                final_count = len(

                    tokenizer.encode(

                        final_text,

                        add_special_tokens=True,

                        truncation=False,

                        verbose=False
                    )
                )

            if final_count > max_tokens:

                raise ValueError(
                    "Unable to split oversized chunk."
                )

            if piece:

                split_metadata = metadata.copy()

                split_metadata.update({

                    "token_count": final_count,

                    "chunk_length": len(final_text),

                    "token_split": True,

                    "part_number": part_number
                })

                final_chunks.append({

                    "text": final_text,

                    "metadata": split_metadata
                })

                maximum_after = max(
                    maximum_after,
                    final_count
                )

                part_number += 1

            if end >= len(offsets):

                break

            start = max(
                start + 1,
                end - token_overlap
            )

    print("\n" + "=" * 65)

    print("TOKEN VALIDATION SUMMARY")

    print("=" * 65)

    print(f"Model Token Limit: {max_tokens}")

    print(f"Maximum Tokens Before: {maximum_before}")

    print(f"Maximum Tokens After: {maximum_after}")

    print(f"Oversized Chunks Found: {oversized_count}")

    print(
        f"Chunks After Token Splitting: "
        f"{len(final_chunks)}"
    )

    print("\nOversized Document Types:")

    for document_type, count in oversized_types.items():

        print(f"{document_type}: {count}")

    remaining_oversized = sum(

        1 for chunk in final_chunks

        if chunk["metadata"]["token_count"] > max_tokens
    )

    print(
        f"Remaining Oversized Chunks: "
        f"{remaining_oversized}"
    )

    if remaining_oversized:

        raise ValueError(
            "Token validation failed."
        )

    return final_chunks


# ============================================================
# 15. DUPLICATE CHUNK REMOVAL
# ============================================================

def remove_duplicate_chunks(chunks):

    seen = set()

    unique_chunks = []

    duplicate_count = 0

    for chunk in chunks:

        text = chunk["text"].strip()

        metadata = chunk["metadata"].copy()

        if not text:
            continue

        chunk_id = generate_chunk_id(
            text,
            metadata
        )

        if chunk_id in seen:

            duplicate_count += 1

            continue

        seen.add(chunk_id)

        metadata["chunk_id"] = chunk_id

        metadata["chunk_length"] = len(text)

        unique_chunks.append({

            "text": text,

            "metadata": metadata
        })

    print(
        f"\nDuplicate chunks removed: "
        f"{duplicate_count}"
    )

    return unique_chunks


# ============================================================
# 16. MAIN CHUNKING PIPELINE
# ============================================================

def create_chunks(documents):

    all_chunks = []

    grouped_documents = defaultdict(list)

    # Group extracted pages by PDF source

    for document in documents:

        source = document["metadata"]["source"]

        grouped_documents[source].append(
            document
        )

    # Process each PDF separately

    for source, pdf_documents in grouped_documents.items():

        document_type = (
            pdf_documents[0]["metadata"]["document_type"]
        )

        pdf_path = Path(DATA_DIR) / source

        print("\n" + "-" * 65)

        print(f"Chunking: {source}")

        print(f"Document type: {document_type}")

        file_chunks = []

        # Calendar-specific processing

        if document_type == "calendar":

            file_chunks = chunk_calendar_pdf(
                pdf_path,
                pdf_documents
            )

        # Timetable-specific processing

        elif document_type == "timetable":

            file_chunks = chunk_timetable_pdf(
                pdf_path,
                pdf_documents
            )

        # Academic and general documents

        else:

            for document in pdf_documents:

                document_chunks = (
                    chunk_academic_document(
                        document
                    )
                )

                file_chunks.extend(
                    document_chunks
                )

        print(
            f"Generated chunks: {len(file_chunks)}"
        )

        all_chunks.extend(file_chunks)

    print("\n" + "=" * 65)

    print(
        f"Chunks before filtering: "
        f"{len(all_chunks)}"
    )

    # Quality filtering

    filtered_chunks = filter_low_quality_chunks(
        all_chunks
    )

    # Token validation and splitting

    token_validated_chunks = validate_and_split_tokens(
        filtered_chunks
    )

    # Remove duplicate chunks and generate IDs

    unique_chunks = remove_duplicate_chunks(
        token_validated_chunks
    )

    return unique_chunks


# ============================================================
# 17. CHUNK STATISTICS
# ============================================================

def print_chunk_summary(chunks):

    print("\n" + "=" * 65)

    print("FINAL CHUNKING SUMMARY")

    print("=" * 65)

    if not chunks:

        print("No chunks generated.")

        return

    document_counts = Counter(

        chunk["metadata"]["document_type"]

        for chunk in chunks
    )

    chunk_type_counts = Counter(

        chunk["metadata"]["chunk_type"]

        for chunk in chunks
    )

    lengths = [

        len(chunk["text"])

        for chunk in chunks
    ]

    token_counts = [

        chunk["metadata"].get("token_count", 0)

        for chunk in chunks
    ]

    print(f"Total Unique Chunks: {len(chunks)}")

    print(f"Minimum Chunk Length: {min(lengths)}")

    print(f"Maximum Chunk Length: {max(lengths)}")

    print(
        f"Average Chunk Length: "
        f"{sum(lengths) / len(lengths):.2f}"
    )

    print(
        f"Minimum Token Count: {min(token_counts)}"
    )

    print(
        f"Maximum Token Count: {max(token_counts)}"
    )

    print(
        f"Average Token Count: "
        f"{sum(token_counts) / len(token_counts):.2f}"
    )

    print("\nDOCUMENT TYPE DISTRIBUTION")

    for document_type, count in document_counts.items():

        print(f"{document_type}: {count}")

    print("\nCHUNK TYPE DISTRIBUTION")

    for chunk_type, count in chunk_type_counts.items():

        print(f"{chunk_type}: {count}")

    print("=" * 65)


# ============================================================
# 18. ACADEMIC CHUNK VERIFICATION
# ============================================================

def verify_academic_chunks(chunks):

    print("\n" + "=" * 65)

    print("ACADEMIC CHUNK VERIFICATION")

    print("=" * 65)

    # These section numbers are used only for testing

    selected_sections = {
        "7.7",
        "13.1"
    }

    found_sections = set()

    for chunk in chunks:

        metadata = chunk["metadata"]

        if metadata.get(
            "document_type"
        ) != "regulation":

            continue

        section = metadata.get("section", "")

        if section not in selected_sections:

            continue

        found_sections.add(section)

        print(f"\nSection: {section}")

        print(f"Page: {metadata['page']}")

        print(
            f"Token Count: "
            f"{metadata.get('token_count', 0)}"
        )

        print("\nContent:")

        print(chunk["text"][:1000])

        print("-" * 65)

    missing_sections = (
        selected_sections - found_sections
    )

    if missing_sections:

        print(
            "Sections requiring inspection:",
            sorted(missing_sections)
        )


# ============================================================
# 19. SAVE PROCESSED CHUNKS
# ============================================================

def save_chunks(chunks):

    if not chunks:

        raise ValueError(
            "Cannot save an empty chunk collection."
        )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_file = (
        PROCESSED_DIR / "chunks.tmp"
    )

    # Write to temporary file first

    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(

            chunks,

            file,

            ensure_ascii=False,

            indent=2
        )

    # Replace only after successful writing

    temporary_file.replace(CHUNKS_FILE)

    file_size = (
        CHUNKS_FILE.stat().st_size / (1024 * 1024)
    )

    print("\n" + "=" * 65)

    print("CHUNK STORAGE SUMMARY")

    print("=" * 65)

    print("Chunks saved successfully.")

    print(f"Location: {CHUNKS_FILE}")

    print(f"Total saved chunks: {len(chunks)}")

    print(f"File size: {file_size:.2f} MB")


# ============================================================
# 20. LOAD SAVED CHUNKS
# ============================================================

def load_saved_chunks():

    if not CHUNKS_FILE.exists():

        raise FileNotFoundError(
            "chunks.json not found. "
            "Run the chunking pipeline first."
        )

    with open(
        CHUNKS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    print(
        f"Loaded {len(chunks)} saved chunks."
    )

    return chunks


# ============================================================
# 21. EXECUTE CHUNKING PIPELINE
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 65)

    print("GITAM COLLEGE KNOWLEDGE ASSISTANT")

    print("DOCUMENT CHUNKING PIPELINE")

    print("=" * 65)

    # Step 1: Load PDF documents

    print("\nStarting PDF extraction...")

    documents = load_all_pdfs()

    if not documents:

        raise SystemExit(
            "No documents were extracted."
        )

    # Step 2: Create chunks

    print("\nStarting document chunking...")

    chunks = create_chunks(documents)

    if not chunks:

        raise SystemExit(
            "No chunks were generated."
        )

    # Step 3: Display statistics

    print_chunk_summary(chunks)

    # Step 4: Verify academic sections

    verify_academic_chunks(chunks)

    # Step 5: Save chunks

    save_chunks(chunks)

    print("\n" + "=" * 65)

    print("CHUNKING COMPLETED SUCCESSFULLY")

    print("Existing ChromaDB remains unchanged.")

    print("=" * 65)
