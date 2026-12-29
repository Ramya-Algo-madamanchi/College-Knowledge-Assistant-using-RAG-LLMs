"""Answer orchestration, session-independent cache and CLI."""

import time
from functools import lru_cache
from langchain_ollama import ChatOllama
from .settings import (
    MODEL_NAME,
    TOP_K,
    MAX_ATTEMPTS,
    CACHE_SIZE,
    DEBUG,
    SHOW_PERFORMANCE,
    USE_DIRECT_EXTRACTION,
    USE_RELEVANCE_FILTER,
    SEMANTIC_THRESHOLD,
    BM25_THRESHOLD,
    FALLBACK_MESSAGE,
    VALIDATION_MESSAGE,
    STUDENT_ACCESS_MESSAGE,
)
from .retriever import retrieve, detect_question_type
from .prompting import select_top_k, build_context, build_prompt, display_performance
from .evidence import (
    parse_response,
    validate_answer_quality,
    validate_evidence,
    validate_numbers,
    format_answer,
)
from .credits import extract_direct_answer
from .calendar_lookup import calendar_answer
from .timetable import sessional_lookup, get_timetable_records
from .supplementary import supplementary_answer

llm = ChatOllama(
    model=MODEL_NAME,
    base_url="http://127.0.0.1:11434",
    temperature=0,
    num_predict=250,
    num_ctx=4096,
    keep_alive="10m",
    format="json",
)


def generate_uncached_answer(question):
    question_type = detect_question_type(question)
    if question_type == "student":
        return STUDENT_ACCESS_MESSAGE, []
    # STRUCTURED TIMETABLE LOOKUP
    if USE_DIRECT_EXTRACTION:
        for label, lookup in [
            ("timetable", lambda q: sessional_lookup(q, get_timetable_records)),
            ("calendar", calendar_answer),
            ("supplementary", supplementary_answer),
        ]:
            start = time.perf_counter()
            result = lookup(question)
            if result is not None:
                if SHOW_PERFORMANCE:
                    print(
                        f"Structured {label} lookup in {time.perf_counter()-start:.3f}s. LLM skipped."
                    )
                return result
    selected_top_k = select_top_k(question, question_type)
    # RETRIEVAL
    retrieval_start = time.perf_counter()
    results = retrieve(question, top_k=selected_top_k)
    retrieval_time = time.perf_counter() - retrieval_start
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    if SHOW_PERFORMANCE:
        print("\n" + "=" * 55)
        print("RETRIEVAL REPORT")
        print("=" * 55)
        print(f"Question Type: {question_type}")
        print(f"Selected Top K: {selected_top_k}")
        print(f"Retrieved Chunks: {len(documents)}")
        print(f"Retrieval Time: " f"{retrieval_time:.2f} seconds")
        print("=" * 55)
    if not documents:
        return FALLBACK_MESSAGE, []
    if len(documents) != len(metadatas):
        return VALIDATION_MESSAGE, []
    # DIRECT FACTUAL EXTRACTION
    # RETRIEVAL RELEVANCE VALIDATION
    semantic_score = results.get("best_semantic_score")
    bm25_score = results.get("best_bm25_score")
    if SHOW_PERFORMANCE:
        print()
        print("=" * 55)
        print("RELEVANCE REPORT")
        print("=" * 55)
        print("Semantic Score:", semantic_score)
        print("BM25 Score:", bm25_score)
        print("=" * 55)
    # EARLY OUT-OF-SCOPE REJECTION
    if (
        USE_RELEVANCE_FILTER
        and question_type == "general"
        and semantic_score is not None
        and bm25_score is not None
        and semantic_score < SEMANTIC_THRESHOLD
        and bm25_score < BM25_THRESHOLD
    ):
        if SHOW_PERFORMANCE:
            print()
            print("=" * 55)
            print("OUT-OF-SCOPE QUESTION DETECTED")
            print("=" * 55)
            print("Document relevance: LOW")
            print("LLM generation: SKIPPED")
            print("Response: FALLBACK")
            print("=" * 55)
        return FALLBACK_MESSAGE, []
    # DIRECT FACTUAL EXTRACTION
    if USE_DIRECT_EXTRACTION:
        direct_start = time.perf_counter()
        direct_result = extract_direct_answer(
            question, documents, metadatas, question_type
        )
        if direct_result is not None:
            extraction_time = time.perf_counter() - direct_start
            if SHOW_PERFORMANCE:
                print("\n" + "=" * 55)
                print("DIRECT FACTUAL EXTRACTION")
                print("=" * 55)
                if direct_result[1]:
                    print("Evidence validation: PASSED")
                else:
                    print("Evidence validation: " "CONFLICT DETECTED")
                print("LLM generation: SKIPPED")
                print(f"Extraction Time: " f"{extraction_time:.4f} seconds")
                print("=" * 55)
            return direct_result
    # LLM FALLBACK
    if SHOW_PERFORMANCE:
        print("\nUsing LLM generation.")
    context = build_context(documents, metadatas)
    if DEBUG:
        print("\nRETRIEVED CONTEXT:")
        print(context)
    retry_reason = ""
    # ANSWER GENERATION
    for attempt in range(MAX_ATTEMPTS):
        if SHOW_PERFORMANCE:
            print(f"\nGeneration attempt: " f"{attempt + 1}/{MAX_ATTEMPTS}")
        prompt = build_prompt(question, context, question_type, retry_reason)
        response = llm.invoke(prompt)
        if SHOW_PERFORMANCE:
            display_performance(response)
        if DEBUG:
            print("\nRAW LLM RESPONSE:")
            print(response.content)
        # RESPONSE VALIDATION
        try:
            answer, evidence = parse_response(response)
            if not answer and not evidence:
                return FALLBACK_MESSAGE, []
            if not validate_answer_quality(answer):
                raise ValueError("Invalid or empty answer.")
            if not evidence:
                raise ValueError("Supporting evidence is missing.")
            sources, verified_quotes = validate_evidence(evidence, documents, metadatas)
            if not sources:
                raise ValueError("No verified sources available.")
            if not validate_numbers(answer, verified_quotes, question_type):
                raise ValueError("Unsupported numerical values.")
            final_answer = format_answer(answer, question)
            if DEBUG:
                print("\nAnswer validation successful.")
            return final_answer, sources
        except (ValueError, TypeError, AttributeError) as error:
            retry_reason = str(error)
            if DEBUG or SHOW_PERFORMANCE:
                print(f"\nValidation failed: {error}")
                if attempt + 1 < MAX_ATTEMPTS:
                    print("Retrying generation...")
    return VALIDATION_MESSAGE, []


class UncacheableResponse(Exception):
    def __init__(self, answer, sources):
        super().__init__(answer)
        self.answer = answer
        self.sources = sources


@lru_cache(maxsize=CACHE_SIZE)
def generate_cached_answer(question):
    answer, sources = generate_uncached_answer(question)
    # Only cache answers with verified sources.
    if not sources:
        raise UncacheableResponse(answer, sources)
    return answer, sources


def generate_answer(question):
    if not isinstance(question, str):
        return "Please enter a valid question.", []
    if not question.strip():
        return "Please enter a valid question.", []
    question = " ".join(question.strip().split())
    if detect_question_type(question) == "student":
        return STUDENT_ACCESS_MESSAGE, []
    cache_before = generate_cached_answer.cache_info()
    try:
        answer, sources = generate_cached_answer(question)
    except UncacheableResponse as response:
        return response.answer, response.sources
    cache_after = generate_cached_answer.cache_info()
    if SHOW_PERFORMANCE:
        if cache_after.hits > cache_before.hits:
            print("\nCache HIT: Saved response reused.")
        else:
            print("\nCache MISS: New response generated.")
        print(f"Cached Questions: " f"{cache_after.currsize}/{CACHE_SIZE}")
    return answer, [dict(source) for source in sources]


def clear_response_cache():
    generate_cached_answer.cache_clear()
    print("\nResponse cache cleared successfully.")


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("GITAM COLLEGE KNOWLEDGE ASSISTANT")
    print("ADAPTIVE HYBRID RAG PIPELINE")
    print("=" * 65)
    print(f"LLM Model: {MODEL_NAME}")
    print(f"Maximum Top K: {TOP_K}")
    print(f"Debug Mode: {DEBUG}")
    print(f"Maximum Attempts: {MAX_ATTEMPTS}")
    print(f"Cache Size: {CACHE_SIZE}")
    print(f"Direct Extraction: " f"{USE_DIRECT_EXTRACTION}")
    print(f"Performance Monitoring: " f"{SHOW_PERFORMANCE}")
    print("\nCommands:")
    print("exit  - Stop the application")
    print("clear - Clear response cache")
    print("stats - Display cache statistics")
    while True:
        try:
            question = input("\nYou: ").strip()
            if question.lower() in ["exit", "quit"]:
                print("\nGoodbye!")
                break
            if question.lower() == "clear":
                clear_response_cache()
                continue
            if question.lower() == "stats":
                print("\nCache Statistics:", generate_cached_answer.cache_info())
                continue
            if not question:
                continue
            start_time = time.perf_counter()
            answer, sources = generate_answer(question)
            total_time = time.perf_counter() - start_time
            print("\n" + "=" * 65)
            print("ASSISTANT")
            print("=" * 65)
            print(answer)
            if sources:
                print("\nSources:")
                for index, metadata in enumerate(sources, start=1):
                    source = metadata.get("source", "Unknown source")
                    page = metadata.get("page", "Unknown")
                    print(f"{index}. {source} " f"— Page {page}")
            print(f"\nTotal Response Time: " f"{total_time:.2f} seconds")
            print("\n" + "=" * 65)
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        except Exception as error:
            print("\nError:", error)
