import re
import chromadb
from pathlib import Path
from functools import lru_cache
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

BASE_DIR = Path(__file__).resolve().parents[2]
VECTOR_DB_DIR = BASE_DIR / "vector_db_v2"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K = 5
CANDIDATE_COUNT = 20
RERANK_CANDIDATES = 15
RRF_CONSTANT = 60
USE_RERANKER = False
if not VECTOR_DB_DIR.exists():
    raise FileNotFoundError("vector_db_v2 was not found.")
client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
academic_collection = client.get_collection(name="college_academic_v2")
timetable_collection = client.get_collection(name="college_timetable_v2")
COLLECTIONS = {"academic": academic_collection, "timetable": timetable_collection}
print("\nLoading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)
print("Embedding model loaded successfully.")


@lru_cache(maxsize=1)
def load_reranker():
    print("\nLoading Cross-Encoder reranker...")
    model = CrossEncoder(RERANKER_MODEL, max_length=512)
    print("Reranker loaded successfully.")
    return model


STOP_WORDS = {
    "what",
    "is",
    "are",
    "the",
    "a",
    "an",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "or",
    "how",
    "many",
    "much",
    "does",
    "do",
    "tell",
    "me",
    "can",
    "i",
    "my",
    "with",
    "from",
    "by",
    "be",
    "at",
    "which",
    "where",
    "who",
    "about",
    "please",
    "give",
    "explain",
}


def normalize_text(text):
    return " ".join(str(text).lower().split())


def tokenize(text):
    text = normalize_text(text)
    words = re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text)
    return [word for word in words if word not in STOP_WORDS]


def detect_course_code(question):
    match = re.search(r"\b(?:\d{2})?[A-Z]{2,6}\d{3,4}\b", question.upper())
    if match:
        return match.group()
    return None


def detect_academic_year(question):
    match = re.search(r"\b(20\d{2})\s*[-_/–]\s*(\d{2,4})\b", question)
    if match:
        start_year = match.group(1)
        end_year = match.group(2)[-2:]
        return f"{start_year}-{end_year}"
    return None


def is_student_query(question):
    q = normalize_text(question)
    student_terms = [
        "registration number",
        "registration no",
        "roll number",
        "reg no",
        "my exam slot",
        "my examination slot",
        "my seating arrangement",
        "my registration number",
    ]
    if any(term in q for term in student_terms):
        return True
    if re.search(r"\b\d{10}\b", question):
        return True
    if re.search(
        r"\b(?=[A-Za-z0-9]{15}\b)" r"(?=[A-Za-z0-9]*\d)" r"[A-Za-z0-9]{15}\b", question
    ):
        return True
    return False


# SUPPLEMENTARY DOCUMENT SELECTION
def supplementary_source(question):
    q = normalize_text(question)
    if not re.search(r"\b(?:supplementary|supply|supple)\b", q):
        return None
    matches = re.findall(r"\b(march|june)\s+(2026)\b", q)
    if len(matches) != 1:
        return None
    month, year = matches[0]
    sources = {
        ("march", "2026"): "supplementary_examination_march_2026.pdf",
        ("june", "2026"): "cse_supplementary_examination_notification_june_2026.pdf",
    }
    return sources.get((month, year))


def detect_question_type(question):
    q = normalize_text(question)
    calendar_terms = [
        "academic calendar",
        "last working day",
        "last day of classes",
        "closure of class work",
        "commencement of class work",
        "semester break",
        "semester start",
        "semester end",
        "holidays",
        "holiday",
        "add/drop",
        "course registration",
        "working days",
        "class work",
        "commencement of classes",
        "end of classes",
    ]
    timetable_terms = [
        "timetable",
        "time table",
        "exam date",
        "exam time",
        "exam session",
        "exam schedule",
        "examination schedule",
        "examination date",
        "exam slot",
        "when is the exam",
        "when is my exam",
    ]
    regulation_terms = [
        "credit requirement",
        "degree requirement",
        "degree eligibility",
        "graduation",
        "graduate",
        "award of degree",
        "award of a degree",
        "award of the degree",
        "awarding a degree",
        "awarding the degree",
        "degree award",
        "degree completion",
        "complete a degree",
        "completion of degree",
        "graduation requirements",
        "cgpa",
        "gpa",
        "academic probation",
        "academic break",
        "attendance",
        "promotion",
        "eligibility",
        "minimum credits",
        "maximum duration",
        "academic regulation",
        "degree conditions",
        "programme duration",
    ]
    syllabus_terms = [
        "syllabus",
        "curriculum",
        "programme core",
        "program core",
        "faculty core",
        "university core",
        "open elective",
        "programme elective",
        "course structure",
        "subjects",
        "course credits",
        "core courses",
    ]
    if is_student_query(question):
        return "student"
    # ENHANCED QUERY CLASSIFICATION
    # Personal examination information
    if re.search(r"\bmy (?:next |upcoming )?" r"(?:exam(?:ination)?s?|timetable)\b", q):
        return "student"
    # Examination timetable detection
    if supplementary_source(question):
        return "supplementary"
    if (
        re.search(r"\b(?:freshers?|first[- ]year|senior)\b", q)
        and "classes" in q
        and "sem" in q
        and "exam" not in q
    ):
        return "calendar"
    exam_pattern = re.search(
        r"\b(?:sessionals?|supplementary|" r"exams?|examinations?)\b", q
    )
    schedule_pattern = re.search(
        r"\b(?:when|dates?|times?|sessions?|"
        r"scheduled|begin|start|timetable|slots?)\b",
        q,
    )
    if exam_pattern and schedule_pattern:
        return "timetable"
    # Non-credit course regulations
    if re.search(r"\bnon[- ]credit courses?\b", q):
        return "regulation"
    if any(term in q for term in calendar_terms):
        return "calendar"
    if any(term in q for term in timetable_terms):
        return "timetable"
    if detect_course_code(question) and any(
        term in q for term in ["exam", "session", "date"]
    ):
        return "timetable"
    if any(term in q for term in syllabus_terms):
        return "syllabus"
    if any(term in q for term in regulation_terms):
        return "regulation"
    if "degree" in q and any(
        term in q
        for term in [
            "condition",
            "requirement",
            "award",
            "complete",
            "obtain",
            "eligible",
        ]
    ):
        return "regulation"
    if "credit" in q and any(
        term in q
        for term in ["complete", "degree", "total", "minimum", "graduate", "required"]
    ):
        return "regulation"
    if "calendar" in q or "odd semester" in q or "even semester" in q:
        return "calendar"
    return "general"


def expand_query(question):
    q = normalize_text(question)
    question_type = detect_question_type(question)
    additional_terms = []
    if question_type == "regulation":
        if "credit" in q:
            additional_terms.extend(
                [
                    "minimum number of credits",
                    "minimum credit requirements",
                    "four-year undergraduate programme",
                    "degree credit requirement",
                ]
            )
        if "cgpa" in q or "gpa" in q:
            additional_terms.extend(
                ["minimum CGPA", "GPA requirement", "degree requirements"]
            )
        if "degree" in q or "graduation" in q:
            additional_terms.extend(
                [
                    "degree requirements",
                    "approved curriculum",
                    "successful completion",
                    "award of the degree",
                ]
            )
        if "attendance" in q:
            additional_terms.extend(
                ["attendance policy", "minimum attendance", "attendance requirement"]
            )
        if "probation" in q:
            additional_terms.extend(["academic probation", "promotion requirements"])
    elif question_type == "calendar":
        if "last working day" in q or "last day" in q:
            additional_terms.extend(["closure of class work", "end of regular classes"])
        if "start" in q or "commencement" in q:
            additional_terms.append("commencement of class work")
    elif question_type == "syllabus":
        if "credit" in q:
            additional_terms.extend(
                ["course category", "programme structure", "minimum credits"]
            )
    elif question_type == "timetable":
        additional_terms.extend(["examination timetable", "exam date", "session"])
    return " ".join([question] + list(dict.fromkeys(additional_terms)))


def select_collection(question_type):
    if question_type == "student":
        return None
    if question_type == "timetable":
        return "timetable"
    return "academic"


@lru_cache(maxsize=2)
def build_bm25_index(collection_name):
    collection = COLLECTIONS[collection_name]
    results = collection.get(include=["documents", "metadatas"])
    documents = results["documents"]
    metadatas = results["metadatas"]
    ids = results["ids"]
    if not documents:
        return None, [], [], []
    tokenized_documents = [tokenize(document) for document in documents]
    bm25 = BM25Okapi(tokenized_documents)
    return (bm25, documents, metadatas, ids)


def semantic_search(question, collection_name, top_k=CANDIDATE_COUNT, where=None):
    collection = COLLECTIONS[collection_name]
    collection_size = collection.count()
    if collection_size == 0:
        return []
    query_embedding = embedding_model.encode(
        question, normalize_embeddings=True, show_progress_bar=False
    )
    query_parameters = {
        "query_embeddings": [query_embedding.tolist()],
        "n_results": min(top_k, collection_size),
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        query_parameters["where"] = where
    results = collection.query(**query_parameters)
    candidates = []
    for rank, (chunk_id, document, metadata, distance) in enumerate(
        zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ),
        start=1,
    ):
        candidates.append(
            {
                "id": chunk_id,
                "document": document,
                "metadata": metadata,
                "semantic_rank": rank,
                "similarity": 1 - distance,
            }
        )
    return candidates


def keyword_search(question, collection_name, top_k=CANDIDATE_COUNT, where=None):
    bm25, documents, metadatas, ids = build_bm25_index(collection_name)
    if bm25 is None:
        return []
    query_tokens = list(dict.fromkeys(tokenize(question)))
    if not query_tokens:
        return []
    scores = bm25.get_scores(query_tokens)
    ranked_indices = sorted(
        range(len(scores)), key=lambda index: scores[index], reverse=True
    )
    candidates = []
    for index in ranked_indices:
        if scores[index] <= 0:
            continue
        metadata = metadatas[index]
        if where:
            if not all(metadata.get(key) == value for key, value in where.items()):
                continue
        candidates.append(
            {
                "id": ids[index],
                "document": documents[index],
                "metadata": metadata,
                "keyword_rank": len(candidates) + 1,
                "bm25_score": float(scores[index]),
            }
        )
        if len(candidates) >= top_k:
            break
    return candidates


def metadata_boost(question, metadata, document):
    q = normalize_text(question)
    document_lower = normalize_text(document)
    question_type = detect_question_type(question)
    source = metadata.get("source", "").lower()
    document_type = metadata.get("document_type", "")
    requested_year = detect_academic_year(question)
    document_year = metadata.get("academic_year", "Unknown")
    boost = 0.0
    # Academic year preference
    if requested_year:
        if requested_year == document_year:
            boost += 0.008
        elif document_year != "Unknown":
            boost -= 0.008
    # Academic regulations
    if question_type == "regulation":
        if document_type == "regulation":
            boost += 0.008
        if "credit" in q:
            if (
                "minimum number of credits" in document_lower
                or "minimum credit requirements" in document_lower
            ):
                boost += 0.006
            if re.search(r"\b\d+\s+credits?\b", document_lower):
                boost += 0.004
        if "cgpa" in q or "gpa" in q:
            if "minimum cgpa" in document_lower or "gpa requirement" in document_lower:
                boost += 0.008
        if "degree" in q or "graduation" in q:
            if "degree requirements" in document_lower:
                boost += 0.008
    # Syllabus
    elif question_type == "syllabus":
        if document_type == "syllabus":
            boost += 0.008
        if "aiml" in q or "ai & ml" in q or "ai/ml" in q:
            if "aiml" in source or "iml" in source:
                boost += 0.008
    # Calendar
    elif question_type == "calendar":
        if document_type == "calendar":
            boost += 0.008
        if "odd semester" in q:
            if "odd semester" in document_lower:
                boost += 0.006
            if "even semester" in document_lower:
                boost -= 0.006
        if "even semester" in q:
            if "even semester" in document_lower:
                boost += 0.006
            if "odd semester" in document_lower:
                boost -= 0.006
        if "last working day" in q:
            if "closure of class work" in document_lower:
                boost += 0.010
        if "first year" in q:
            if "first_year" in source:
                boost += 0.006
        if "senior" in q:
            if "senior" in source:
                boost += 0.006
    return boost


def reciprocal_rank_fusion(semantic_results, keyword_results, question):
    candidates = {}
    # Semantic search contribution
    for item in semantic_results:
        chunk_id = item["id"]
        candidates[chunk_id] = {
            "id": chunk_id,
            "document": item["document"],
            "metadata": item["metadata"],
            "semantic_rank": item["semantic_rank"],
            "keyword_rank": None,
            "similarity": item["similarity"],
            "score": 1.0 / (RRF_CONSTANT + item["semantic_rank"]),
        }
    # BM25 search contribution
    for item in keyword_results:
        chunk_id = item["id"]
        if chunk_id not in candidates:
            candidates[chunk_id] = {
                "id": chunk_id,
                "document": item["document"],
                "metadata": item["metadata"],
                "semantic_rank": None,
                "keyword_rank": None,
                "similarity": None,
                "score": 0.0,
            }
        candidates[chunk_id]["keyword_rank"] = item["keyword_rank"]
        candidates[chunk_id]["score"] += 1.0 / (RRF_CONSTANT + item["keyword_rank"])
    # Metadata relevance contribution
    for item in candidates.values():
        item["score"] += metadata_boost(question, item["metadata"], item["document"])
    ranked_results = sorted(
        candidates.values(), key=lambda item: item["score"], reverse=True
    )
    return ranked_results


def remove_duplicate_results(ranked_results, top_k):
    seen = set()
    unique_results = []
    for item in ranked_results:
        normalized_document = normalize_text(item["document"])
        if not normalized_document:
            continue
        if normalized_document in seen:
            continue
        seen.add(normalized_document)
        unique_results.append(item)
        if len(unique_results) >= top_k:
            break
    return unique_results


def rerank_results(question, candidates, top_k=TOP_K):
    if not candidates:
        return []
    reranker = load_reranker()
    # Create question-document pairs
    pairs = []
    for item in candidates:
        metadata = item["metadata"]
        source = metadata.get("source", "")
        academic_year = metadata.get("academic_year", "Unknown")
        document = item["document"]
        passage = (
            f"Document: {source}\n" f"Academic Year: {academic_year}\n" f"{document}"
        )
        pairs.append([question, passage])
    # Predict relevance
    rerank_scores = reranker.predict(pairs, batch_size=8, show_progress_bar=False)
    reranked_results = []
    for item, rerank_score in zip(candidates, rerank_scores):
        updated_item = item.copy()
        updated_item["rerank_score"] = float(rerank_score)
        reranked_results.append(updated_item)
    # Sort by Cross-Encoder relevance
    reranked_results.sort(
        key=lambda item: (item["rerank_score"], item["score"]), reverse=True
    )
    return reranked_results[:top_k]


def format_results(results):
    return {
        "best_semantic_score": None,
        "best_bm25_score": 0.0,
        "documents": [[item["document"] for item in results]],
        "metadatas": [[item["metadata"] for item in results]],
        "scores": [[item["score"] for item in results]],
        "rerank_scores": [[item.get("rerank_score") for item in results]],
    }


def retrieve(question, top_k=TOP_K, use_reranker=USE_RERANKER):
    # Step 1: Input validation
    if not isinstance(question, str):
        return format_results([])
    if not question.strip():
        return format_results([])
    if top_k <= 0:
        return format_results([])
    question = question.strip()
    # Step 2: Question classification
    question_type = detect_question_type(question)
    # Supplementary examination source routing
    supplementary_file = supplementary_source(question)
    if supplementary_file and question_type != "student":
        question_type = "supplementary"
    # Step 3: Collection selection
    collection_name = select_collection(question_type)
    if collection_name is None:
        if __name__ == "__main__":
            print("Student-specific lookup " "requires authentication.")
        return format_results([])
    # Step 4: Query expansion
    expanded_question = expand_query(question)
    # Step 5: Metadata filtering
    where = None
    course_code = detect_course_code(question)
    if supplementary_file:
        where = {"source": supplementary_file}
    elif question_type == "calendar":
        where = {"document_type": "calendar"}
    elif question_type == "timetable" and course_code:
        where = {"course_code": course_code}
    if __name__ == "__main__":
        print()
        print("Original Question:", question)
        print("Question Type:", question_type)
        print("Selected Collection:", collection_name)
        print("Expanded Question:", expanded_question)
        print("Metadata Filter:", where)
    # Step 6: Semantic search
    semantic_results = semantic_search(
        question, collection_name, top_k=max(CANDIDATE_COUNT, top_k), where=where
    )
    # Step 7: BM25 keyword search
    keyword_results = keyword_search(
        expanded_question,
        collection_name,
        top_k=max(CANDIDATE_COUNT, top_k),
        where=where,
    )
    # Step 8: Reciprocal Rank Fusion
    ranked_results = reciprocal_rank_fusion(semantic_results, keyword_results, question)
    # Step 9: Duplicate removal
    unique_results = remove_duplicate_results(
        ranked_results, top_k=max(RERANK_CANDIDATES, top_k)
    )
    # Step 10: Optional reranking
    if use_reranker and unique_results:
        final_results = rerank_results(question, unique_results, top_k=top_k)
    else:
        final_results = unique_results[:top_k]
    # Step 11: Format retrieval results
    results = format_results(final_results)
    # Step 12: Semantic relevance score
    results["best_semantic_score"] = max(
        (item["similarity"] for item in semantic_results), default=None
    )
    # Step 13: BM25 relevance score
    results["best_bm25_score"] = max(
        (item["bm25_score"] for item in keyword_results), default=0.0
    )
    # Step 14: Display relevance report
    if __name__ == "__main__":
        print()
        print("=" * 55)
        print("RELEVANCE REPORT")
        print("=" * 55)
        print("Best Semantic Score:", results["best_semantic_score"])
        print("Best BM25 Score:", results["best_bm25_score"])
        print("=" * 55)
    return results


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("GITAM COLLEGE KNOWLEDGE ASSISTANT")
    print("HYBRID RETRIEVAL WITH CROSS-ENCODER")
    print("=" * 65)
    print(f"Academic records: " f"{academic_collection.count()}")
    print(f"General timetable records: " f"{timetable_collection.count()}")
    print(f"Reranker enabled: {USE_RERANKER}")
    print("\nType 'exit' to stop.")
    while True:
        question = input("\nEnter your question: ").strip()
        if question.lower() in ["exit", "quit"]:
            print("\nRetrieval testing completed.")
            break
        if not question:
            continue
        try:
            results = retrieve(question, top_k=5)
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            scores = results["scores"][0]
            rerank_scores = results["rerank_scores"][0]
            if not documents:
                print("\nNo accessible matching documents.")
                continue
            print("\n" + "=" * 65)
            print("RETRIEVED AND RERANKED CHUNKS")
            print("=" * 65)
            for index, (document, metadata, score, rerank_score) in enumerate(
                zip(documents, metadatas, scores, rerank_scores), start=1
            ):
                print(f"\nCHUNK {index}")
                print("-" * 65)
                print(f"Source: " f"{metadata.get('source')}")
                print(f"Page: " f"{metadata.get('page')}")
                print(f"Document Type: " f"{metadata.get('document_type')}")
                print(f"Academic Year: " f"{metadata.get('academic_year')}")
                print(f"Hybrid Score: {score:.6f}")
                if rerank_score is not None:
                    print(f"Rerank Score: " f"{rerank_score:.6f}")
                print("\nContent:")
                print(document)
            print("\n" + "=" * 65)
        except Exception as error:
            print("\nRetrieval Error:", error)
