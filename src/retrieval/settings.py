MODEL_NAME = "llama3.2:3b"
TOP_K = 5
MAX_ATTEMPTS = 2
CACHE_SIZE = 32
DEBUG = False
SHOW_PERFORMANCE = True
USE_DIRECT_EXTRACTION = True
USE_RELEVANCE_FILTER = True
SEMANTIC_THRESHOLD = 0.40
BM25_THRESHOLD = 7.0
FALLBACK_MESSAGE = "I could not find the answer in the " "provided college documents."
VALIDATION_MESSAGE = "I found related documents but could not " "verify the answer."
STUDENT_ACCESS_MESSAGE = (
    "Student-specific examination information " "requires authenticated access."
)
