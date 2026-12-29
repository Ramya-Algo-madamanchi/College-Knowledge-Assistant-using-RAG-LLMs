import re
import shutil
import pymupdf
import pytesseract

from PIL import Image
from pathlib import Path


# ==================================================
# 1. PROJECT PATH CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "Data" / "Raw_Data"


# ==================================================
# 2. TESSERACT OCR CONFIGURATION
# ==================================================

TESSERACT_PATH = Path(
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

if shutil.which("tesseract"):

    pytesseract.pytesseract.tesseract_cmd = (
        shutil.which("tesseract")
    )

elif TESSERACT_PATH.exists():

    pytesseract.pytesseract.tesseract_cmd = (
        str(TESSERACT_PATH)
    )


# Minimum readable characters before trying OCR

MIN_TEXT_LENGTH = 40

OCR_DPI = 300


# ==================================================
# 3. DOCUMENT TYPE DETECTION
# ==================================================

def detect_document_type(filename):

    filename = filename.lower()

    if "calendar" in filename:
        return "calendar"

    elif "timetable" in filename:
        return "timetable"

    elif "syllabus" in filename:
        return "syllabus"

    elif "regulation" in filename:
        return "regulation"

    elif "conduct" in filename:
        return "code_of_conduct"

    elif "policy" in filename:
        return "policy"

    elif "notification" in filename:
        return "notification"

    elif "registration" in filename:
        return "registration"

    elif "examination" in filename:
        return "examination"

    elif "bits" in filename:
        return "newsletter"

    return "general"


# ==================================================
# 4. ACADEMIC YEAR EXTRACTION
# ==================================================

def extract_academic_year(filename):

    match = re.search(
        r"(20\d{2})[-_](\d{2})(?!\d)",
        filename
    )

    if match:

        return (
            f"{match.group(1)}-{match.group(2)}"
        )

    return "Unknown"


# ==================================================
# 5. TEXT CLEANING
# ==================================================

def clean_text(text):

    if not text:
        return ""

    # Remove null characters

    text = text.replace("\x00", "")

    # Normalize line endings

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unnecessary horizontal spaces

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # Reduce excessive blank lines

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# ==================================================
# 6. OCR TEXT EXTRACTION
# ==================================================

def extract_text_using_ocr(page):

    # Convert PDF page into an image

    pixmap = page.get_pixmap(
        dpi=OCR_DPI,
        colorspace=pymupdf.csRGB,
        alpha=False
    )

    image = Image.frombytes(
        "RGB",
        (pixmap.width, pixmap.height),
        pixmap.samples
    )

    try:

        text = pytesseract.image_to_string(
            image,
            lang="eng",
            config="--oem 3 --psm 3",
            timeout=120
        )

        return clean_text(text)

    finally:

        image.close()


# ==================================================
# 7. PAGE-LEVEL TEXT EXTRACTION
# ==================================================

def extract_page_text(page):

    normal_text = ""

    try:

        normal_text = page.get_text(
            "text",
            sort=True
        )

        normal_text = clean_text(normal_text)

    except Exception as error:

        print(
            f"Normal extraction error: {error}"
        )

    # Count non-whitespace characters

    character_count = len(
        re.sub(r"\s+", "", normal_text)
    )

    # Use normal extraction if sufficient

    if character_count >= MIN_TEXT_LENGTH:

        return normal_text, "normal"

    # Otherwise attempt OCR

    try:

        ocr_text = extract_text_using_ocr(page)

        if len(ocr_text) > len(normal_text):

            return ocr_text, "ocr"

    except Exception as error:

        print(f"OCR error: {error}")

    # Preserve available original text

    if normal_text:

        return normal_text, "short_text"

    return "", "empty"


# ==================================================
# 8. LOAD A SINGLE PDF
# ==================================================

def load_pdf(pdf_path):

    pdf_path = Path(pdf_path)

    documents = []

    document_type = detect_document_type(
        pdf_path.name
    )

    academic_year = extract_academic_year(
        pdf_path.name
    )

    normal_pages = 0
    ocr_pages = 0
    short_pages = 0
    empty_pages = 0
    failed_pages = 0

    print("\n" + "=" * 65)

    print(f"Processing: {pdf_path.name}")

    print(f"Document Type: {document_type}")

    print(f"Academic Year: {academic_year}")

    try:

        with pymupdf.open(pdf_path) as pdf:

            total_pages = len(pdf)

            print(f"Total Pages: {total_pages}")

            for page_index in range(total_pages):

                page_number = page_index + 1

                try:

                    page = pdf[page_index]

                    text, extraction_method = (
                        extract_page_text(page)
                    )

                    if extraction_method == "normal":

                        normal_pages += 1

                    elif extraction_method == "ocr":

                        ocr_pages += 1

                        print(
                            f"OCR used on page "
                            f"{page_number}"
                        )

                    elif extraction_method == "short_text":

                        short_pages += 1

                        print(
                            f"Short text on page "
                            f"{page_number}"
                        )

                    elif extraction_method == "empty":

                        empty_pages += 1

                        print(
                            f"No text found on page "
                            f"{page_number}"
                        )

                        continue

                    metadata = {

                        "source": pdf_path.name,

                        "page": page_number,

                        "document_type": document_type,

                        "academic_year": academic_year,

                        "extraction_method": (
                            extraction_method
                        )
                    }

                    documents.append({

                        "text": text,

                        "metadata": metadata
                    })

                except Exception as error:

                    failed_pages += 1

                    print(
                        f"Error on page "
                        f"{page_number}: {error}"
                    )

    except Exception as error:

        print(
            f"Failed to open PDF: "
            f"{pdf_path.name}"
        )

        print(f"Error: {error}")

        return []

    print("\nExtraction Summary")

    print(f"Normal Pages: {normal_pages}")

    print(f"OCR Pages: {ocr_pages}")

    print(f"Short Text Pages: {short_pages}")

    print(f"Empty Pages: {empty_pages}")

    print(f"Failed Pages: {failed_pages}")

    print(
        f"Extracted Pages: {len(documents)}"
    )

    return documents


# ==================================================
# 9. LOAD ALL PDF DOCUMENTS
# ==================================================

def load_all_pdfs(data_dir=DATA_DIR):

    data_dir = Path(data_dir)

    all_documents = []

    if not data_dir.exists():

        print(f"Folder not found: {data_dir}")

        return []

    pdf_files = sorted(

        file for file in data_dir.iterdir()

        if file.is_file()

        and file.suffix.lower() == ".pdf"
    )

    print("\n" + "=" * 65)

    print("GITAM COLLEGE KNOWLEDGE ASSISTANT")

    print("HYBRID PDF EXTRACTION")

    print("=" * 65)

    print(f"PDF Folder: {data_dir}")

    print(f"Total PDF Files: {len(pdf_files)}")

    successful_files = 0

    unsuccessful_files = []

    for pdf_file in pdf_files:

        documents = load_pdf(pdf_file)

        if documents:

            all_documents.extend(documents)

            successful_files += 1

        else:

            unsuccessful_files.append(
                pdf_file.name
            )

    # ----------------------------------------------
    # Overall statistics
    # ----------------------------------------------

    total_ocr_pages = sum(

        1 for doc in all_documents

        if doc["metadata"]["extraction_method"]
        == "ocr"
    )

    total_characters = sum(

        len(doc["text"])

        for doc in all_documents
    )

    print("\n" + "=" * 65)

    print("FINAL EXTRACTION SUMMARY")

    print("=" * 65)

    print(f"Total PDF Files: {len(pdf_files)}")

    print(
        f"PDFs With Extracted Text: "
        f"{successful_files}"
    )

    print(
        f"PDFs Without Extracted Text: "
        f"{len(unsuccessful_files)}"
    )

    print(
        f"Total Extracted Pages: "
        f"{len(all_documents)}"
    )

    print(f"Total OCR Pages: {total_ocr_pages}")

    print(
        f"Total Characters: "
        f"{total_characters:,}"
    )

    if unsuccessful_files:

        print("\nFiles requiring attention:")

        for filename in unsuccessful_files:

            print(f"- {filename}")

    print("=" * 65)

    return all_documents


# ==================================================
# 10. TEST PDF EXTRACTION
# ==================================================

if __name__ == "__main__":

    documents = load_all_pdfs()

    if documents:

        print("\nSAMPLE EXTRACTED DOCUMENT")

        print("-" * 65)

        print("\nMetadata:")

        print(documents[0]["metadata"])

        print("\nExtracted Text:")

        print(documents[0]["text"][:500])

        print("\n" + "=" * 65)

        print("PDF extraction completed.")

    else:

        print("\nNo documents extracted.")
