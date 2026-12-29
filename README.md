# 🎓 GITAM College Knowledge Assistant

An AI-powered academic knowledge assistant built using Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), hybrid information retrieval and structured document extraction.

The application enables students to retrieve academic information from official university documents through natural language queries, with supporting document references and page-level citations.

---

## Overview

Students frequently need to search through multiple academic regulations, examination notifications, calendars and syllabus documents to find relevant information.

This project simplifies that process by combining semantic search, keyword-based retrieval, structured metadata extraction and local LLM inference through a conversational interface.

The system is designed to improve information accessibility, reduce manual document searching and minimize unsupported responses.

---

## Application Preview

### 1. Interactive Chat Interface

Students can ask academic questions or explore suggested queries through the Streamlit interface.

![Application Homepage](assets/screenshots/homepage.png)

### 2. Academic Question Answering

The assistant provides document-grounded answers with references to the original document, page number and section.

![Academic Answer](assets/screenshots/academic_answer.png)

### 3. Examination Timetable Retrieval

Structured metadata retrieval identifies matching examination dates, course codes and sessions with supporting references.

![Examination Timetable](assets/screenshots/timetable.png)

### 4. Out-of-Scope Question Handling

The assistant returns a fallback response when the available academic documents do not support an answer.

![Fallback Response](assets/screenshots/fallback.png)

---

## Key Features

- Hybrid semantic and keyword-based information retrieval
- Retrieval-Augmented Generation (RAG)
- Local LLM inference using Ollama
- PDF text extraction and OCR support
- Document chunking and vector embeddings
- Persistent vector storage using ChromaDB
- Reciprocal Rank Fusion (RRF)
- Query classification and expansion
- Metadata-based document filtering
- Structured academic calendar extraction
- Examination timetable lookup
- Dynamic credit requirement extraction
- Evidence and numerical validation
- Document-level and page-level citations
- Out-of-scope query detection
- Response caching
- Interactive Streamlit chat interface
- Automated evaluation and performance monitoring

---

## System Architecture

```mermaid
flowchart TD

    A[Official Academic Documents] --> B[PDF Extraction and OCR]
    B --> C[Document Chunking]
    C --> D[Sentence Transformer Embeddings]
    D --> E[ChromaDB]

    F[Student Query] --> G[Query Classification]
    G --> H{Cached Response?}

    H -->|Yes| I[Return Cached Answer]
    H -->|No| J{Structured Lookup Available?}

    J -->|Yes| K[Metadata and Document Extraction]
    J -->|No| L[Hybrid Retrieval]

    E --> K
    E --> L

    L --> M[Semantic Search]
    L --> N[BM25 Keyword Search]

    M --> O[Reciprocal Rank Fusion]
    N --> O

    O --> P[Relevance Validation]

    P -->|Low Relevance| Q[Fallback Response]
    P -->|Relevant| R{Direct Extraction Possible?}

    R -->|Yes| S[Extract Factual Answer]
    R -->|No| T[Llama 3.2 Generation]

    S --> U[Evidence Validation]
    T --> U

    K --> V[Structured Result Checks]
    V --> W[Answer with Citations]
    U --> W

    W --> X[Streamlit Interface]
    Q --> X
    I --> X
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Large Language Model | Llama 3.2 3B |
| LLM Runtime | Ollama |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Dimensions | 384 |
| Vector Database | ChromaDB |
| Semantic Retrieval | Sentence Transformers |
| Keyword Retrieval | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| PDF Processing | PyMuPDF, pdfplumber |
| OCR | Tesseract, pytesseract |
| Text Splitting | LangChain Text Splitters |
| LLM Integration | LangChain Ollama |
| Frontend | Streamlit |
| Version Control | Git and GitHub |
| Development Environment | VS Code, Ubuntu, WSL |

---

## Project Structure

```text
College-Knowledge-Assistant/
│
├── src/
│   ├── ingestion/
│   │   ├── pdf_loader.py
│   │   ├── chunker.py
│   │   ├── embedder.py
│   │   └── test_timetable.py
│   │
│   └── retrieval/
│       ├── rag.py
│       ├── retriever.py
│       ├── calendar_lookup.py
│       ├── credits.py
│       ├── evidence.py
│       ├── prompting.py
│       ├── settings.py
│       ├── supplementary.py
│       └── timetable.py
│
├── app.py
├── check_rag.py
├── evaluate_rag.py
├── evaluate_unseen.py
├── live_check.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Supported Document Categories

| Category | Supported Information |
|---|---|
| Academic Regulations | Degree requirements, CGPA, credits and academic policies |
| Course Syllabi | Course codes, curriculum and credit distribution |
| Academic Calendars | Semester commencement and closure dates |
| Examination Timetables | Course-specific examination dates and sessions |
| Supplementary Notifications | Examination schedules, fees and registration conditions |
| Student Guidelines | General institutional rules and policies |

Coverage depends on the documents available in the local knowledge base.

---

## How It Works

### 1. Document Ingestion

Academic PDF documents are processed using PyMuPDF and pdfplumber.

Tesseract OCR is used for scanned pages when regular text extraction is insufficient.

### 2. Document Chunking

Extracted content is divided into smaller chunks while retaining relevant metadata, including:

- Source document
- Page number
- Academic year
- Document category
- Course code
- Examination date
- Examination session

Metadata availability depends on the document type.

### 3. Embedding Generation

The all-MiniLM-L6-v2 model converts document chunks into 384-dimensional vector embeddings.

These embeddings are stored in persistent ChromaDB collections.

### 4. Hybrid Retrieval

The retrieval pipeline combines:

- Semantic search for contextual similarity
- BM25 for keyword matching
- Reciprocal Rank Fusion for combining ranked results
- Metadata filtering for document selection

### 5. Adaptive Answer Generation

The application selects an answering method based on the question and available evidence.

| Query Type | Processing Method |
|---|---|
| Supported credit requirements | Direct factual extraction |
| Supported calendar events | Structured calendar lookup |
| Supported examination schedules | Metadata-based retrieval |
| Complex academic questions | Retrieval-Augmented Generation |
| Repeated verified questions | Response caching |
| Low-relevance general queries | Early fallback |

### 6. Evidence Validation

LLM-generated answers undergo validation before being displayed.

The validation process checks:

- JSON response structure
- Source identifiers
- Supporting quotations
- Numerical consistency
- Availability of supporting evidence

When validation fails, the system may retry generation or return an unverified-response message.

---

## Performance Evaluation

The application was evaluated using automated question sets covering academic regulations, syllabi, calendars, examination schedules and unrelated queries.

### Version 1 vs Version 2

The same 30-question development benchmark was used for both versions.

| Metric | Version 1 | Version 2 |
|---|---:|---:|
| Total Questions | 30 | 30 |
| Average Response Time | 47.92 s | 10.14 s |
| Median Response Time | 41.73 s | 0.11 s |
| Maximum Response Time | 179.40 s | 88.45 s |
| Unverified Responses | 6 | 4 |
| Execution Errors | 0 | 0 |
| Unrelated Query Refusal Rate | 100% | 100% |

### Performance Improvements

- 78.84% reduction in average response latency on the development benchmark.
- Reduced unnecessary LLM invocations through structured extraction.
- Improved handling of calendar and examination timetable queries.
- Successful completion of 16 offline regression tests.

### Additional 20-Question Evaluation

| Metric | Result |
|---|---:|
| Total Questions | 20 |
| Average Response Time | 21.53 s |
| Median Response Time | 5.62 s |
| Responses judged correct | 16 |
| Partially correct responses | 1 |
| Incorrect responses | 1 |
| Unverified responses | 1 |
| Pending complete verification | 1 |
| Execution Errors | 0 |

The additional evaluation included new question formulations and previously covered academic topics.

Results are specific to the evaluated dataset and local hardware. They do not establish general accuracy across all possible academic questions.

---

## Installation and Setup

### Prerequisites

- Python with a compatible virtual environment
- Git
- Ollama
- Tesseract OCR
- Academic PDF documents or a compatible existing vector database

### 1. Clone the repository

```bash
git clone https://github.com/Ramya-Algo-madamanchi/College-Knowledge-Assistant-using-RAG-LLMs.git
```

```bash
cd College-Knowledge-Assistant-using-RAG-LLMs
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

Activate on Linux or WSL:

```bash
source venv/bin/activate
```

Activate on Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
```

For CPU-only PyTorch environments:

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency versions reflect the development environment. Fresh installation compatibility should be verified on the target system.

### 4. Install Tesseract OCR

For Ubuntu or WSL:

```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-eng
```

### 5. Configure Ollama

Install Ollama from:

https://ollama.com

Download the language model:

```bash
ollama pull llama3.2:3b
```

Verify the installation:

```bash
ollama list
```

The application expects Ollama to be accessible at:

```text
http://127.0.0.1:11434
```

### 6. Prepare the knowledge base

The source documents and vector database are excluded from version control.

Place authorized academic documents in:

```text
Data/Raw_Data/
```

The ingestion modules are located in:

```text
src/ingestion/
```

The retrieval pipeline expects a populated database at:

```text
vector_db_v2/
```

Required retrieval collections:

- college_academic_v2
- college_timetable_v2

Review the ingestion configuration and back up any existing database before rebuilding the knowledge base.

A complete clean-environment ingestion workflow is still being validated.

### 7. Run the application

```bash
python -m streamlit run app.py
```

Open the displayed local URL in a browser.

---

## Command-Line Interface

Run the RAG pipeline directly:

```bash
python -m src.retrieval.rag
```

Available commands:

| Command | Purpose |
|---|---|
| exit | Stop the application |
| clear | Clear the response cache |
| stats | Display cache statistics |

---

## Testing and Evaluation

### Offline Regression Tests

```bash
python check_rag.py
```

### Live Paraphrase Evaluation

```bash
python live_check.py
```

### Main Evaluation

```bash
python evaluate_rag.py
```

### Additional Question Evaluation

```bash
python evaluate_unseen.py
```

Evaluation scripts generate CSV reports containing questions, answers, source references, response times and execution outcomes.

Answer correctness and citation quality require verification against the original documents.

---

## Example Queries

- How many credits are required to complete the B.Tech programme?
- What is the minimum CGPA required to obtain a B.Tech degree?
- What is academic probation?
- How many programme core credits are required for B.Tech CSE AI and ML 2025-26?
- When do first-year odd semester classes start in 2026-27?
- When is CSEN2151?
- When do June 2026 supplementary examinations begin?

---

## Privacy and Data Handling

- Local LLM inference through Ollama
- Local vector storage through ChromaDB
- Source documents excluded from the public repository
- Student-specific query restrictions
- Environment files and credentials excluded from version control

The student-specific query restriction is a basic application safeguard. Production use would require authentication and authorization controls.

---

## Current Limitations

- LLM-generated responses can have higher latency on CPU-based hardware.
- Structured extraction depends on supported document formats.
- OCR quality can affect complex tables and notification extraction.
- Some ambiguous questions require additional context.
- Evidence validation cannot guarantee complete factual correctness.
- Document coverage is limited to the indexed knowledge base.
- Conversation history is maintained for display, while questions are processed independently.

---

## Future Enhancements

- Conversational memory
- Improved semantic reranking
- Multi-document reasoning
- Automated knowledge base updates
- Multilingual query support
- Authentication and role-based access
- Improved document layout understanding
- Cloud deployment and scalability

---

## Academic Project

**Project:** College Knowledge Assistant using RAG and LLMs

**Institution:** GITAM (Deemed to be University), Bengaluru Campus

**Programme:** B.Tech Computer Science and Engineering — Artificial Intelligence and Machine Learning

**Batch:** 2023–2027

### Project Team

- Madamanchi Ramya — Team Lead
- K. Bhavani
- Venkatesh Somaraddi Maraddi
- Madamanchi Karthik

**Project Guide:** Mrs. Kamala L

---

## Disclaimer

This application is an academic capstone project. AI-generated responses should be verified against official university documents before making important academic decisions.
