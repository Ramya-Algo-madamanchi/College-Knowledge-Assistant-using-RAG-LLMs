import json
import chromadb

from pathlib import Path
from collections import defaultdict

from sentence_transformers import SentenceTransformer


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    BASE_DIR / "Data" / "Processed" / "chunks.json"
)

VECTOR_DB_DIR = BASE_DIR / "vector_db_v2"

MODEL_NAME = "all-MiniLM-L6-v2"

BATCH_SIZE = 64

EMBEDDING_DIMENSION = 384


# ============================================================
# 2. COLLECTION CONFIGURATION
# ============================================================

COLLECTION_NAMES = {

    "academic": "college_academic_v2",

    "timetable": "college_timetable_v2",

    "student": "college_student_v2"
}


# ============================================================
# 3. LOAD SAVED CHUNKS
# ============================================================

def load_chunks():

    if not CHUNKS_FILE.exists():

        raise FileNotFoundError(
            "chunks.json not found."
        )

    with open(
        CHUNKS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if not chunks:

        raise ValueError(
            "The chunk file is empty."
        )

    print(f"Total chunks loaded: {len(chunks)}")

    return chunks


# ============================================================
# 4. VALIDATE CHUNKS
# ============================================================

def validate_chunks(chunks, model):

    print("\nValidating chunks...")

    seen_ids = set()

    for index, chunk in enumerate(chunks):

        text = chunk.get("text", "")

        metadata = chunk.get("metadata", {})

        chunk_id = metadata.get("chunk_id")

        if not text.strip():

            raise ValueError(
                f"Empty text at chunk {index}"
            )

        if not chunk_id:

            raise ValueError(
                f"Missing chunk ID at {index}"
            )

        if chunk_id in seen_ids:

            raise ValueError(
                f"Duplicate chunk ID at {index}"
            )

        seen_ids.add(chunk_id)

        token_count = metadata.get("token_count")

        if token_count is None:

            raise ValueError(
                f"Missing token count at {index}"
            )

        if token_count > model.max_seq_length:

            raise ValueError(
                f"Oversized chunk at {index}"
            )

    print("Chunk validation successful.")

    print(f"Unique chunk IDs: {len(seen_ids)}")


# ============================================================
# 5. SEPARATE DOCUMENT COLLECTIONS
# ============================================================

def separate_chunks(chunks):

    grouped_chunks = defaultdict(list)

    for chunk in chunks:

        metadata = chunk["metadata"]

        document_type = metadata.get(
            "document_type",
            "general"
        )

        timetable_type = metadata.get(
            "timetable_type",
            ""
        )

        chunk_type = metadata.get(
            "chunk_type",
            ""
        )

        if document_type == "timetable":

            if (
                timetable_type == "student_timetable"
                or metadata.get("registration_no")
                or chunk_type == "timetable_fallback"
            ):

                # Keep student records and unverified
                # OCR timetable text separate

                grouped_chunks["student"].append(
                    chunk
                )

            else:

                grouped_chunks["timetable"].append(
                    chunk
                )

        else:

            grouped_chunks["academic"].append(
                chunk
            )

    print("\nCOLLECTION DISTRIBUTION")

    for category, items in grouped_chunks.items():

        print(f"{category}: {len(items)}")

    return grouped_chunks


# ============================================================
# 6. CLEAN CHROMADB METADATA
# ============================================================

def clean_metadata(metadata):

    cleaned = {}

    for key, value in metadata.items():

        if value is None:
            continue

        if isinstance(
            value,
            (str, int, float, bool)
        ):

            cleaned[key] = value

    return cleaned


# ============================================================
# 7. CONNECT TO CHROMADB
# ============================================================

def connect_database():

    VECTOR_DB_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    print("\nChromaDB connected.")

    print(f"Database location: {VECTOR_DB_DIR}")

    return client


# ============================================================
# 8. CREATE OR LOAD COLLECTION
# ============================================================

def get_collection(client, collection_name):

    collection = client.get_or_create_collection(

        name=collection_name,

        metadata={
            "hnsw:space": "cosine"
        }
    )

    print(f"\nCollection: {collection_name}")

    print(f"Existing records: {collection.count()}")

    return collection


# ============================================================
# 9. GENERATE AND STORE EMBEDDINGS
# ============================================================

def store_embeddings(
    collection,
    chunks,
    model
):

    total_chunks = len(chunks)

    if total_chunks == 0:

        print("No chunks available.")

        return

    print(
        f"\nProcessing {total_chunks} chunks..."
    )

    for start in range(
        0,
        total_chunks,
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            total_chunks
        )

        batch = chunks[start:end]

        # Extract text

        texts = [

            chunk["text"]

            for chunk in batch
        ]

        # Extract metadata

        metadatas = [

            clean_metadata(
                chunk["metadata"]
            )

            for chunk in batch
        ]

        # Extract unique chunk IDs

        ids = [

            chunk["metadata"]["chunk_id"]

            for chunk in batch
        ]

        # Generate normalized embeddings

        embeddings = model.encode(

            texts,

            batch_size=32,

            show_progress_bar=False,

            normalize_embeddings=True,

            convert_to_numpy=True
        )

        # Validate embedding dimensions

        if embeddings.shape != (
            len(batch),
            EMBEDDING_DIMENSION
        ):

            raise ValueError(
                "Unexpected embedding dimensions."
            )

        # Insert or update records

        collection.upsert(

            ids=ids,

            documents=texts,

            metadatas=metadatas,

            embeddings=embeddings.tolist()
        )

        progress = (
            end / total_chunks
        ) * 100

        print(
            f"Stored {end}/{total_chunks} "
            f"chunks ({progress:.2f}%)"
        )

    print("\nEmbedding generation completed.")

    print(
        f"Stored records: {collection.count()}"
    )


# ============================================================
# 10. VERIFY STORED RECORDS
# ============================================================

def verify_collection(collection, chunks):

    expected_ids = {

        chunk["metadata"]["chunk_id"]

        for chunk in chunks
    }

    stored_result = collection.get(
        include=[]
    )

    stored_ids = set(
        stored_result["ids"]
    )

    missing_ids = expected_ids - stored_ids

    extra_ids = stored_ids - expected_ids

    print("\nCOLLECTION VERIFICATION")

    print(f"Expected records: {len(expected_ids)}")

    print(f"Stored records: {len(stored_ids)}")

    print(f"Missing records: {len(missing_ids)}")

    print(f"Unexpected records: {len(extra_ids)}")

    if missing_ids or extra_ids:

        raise ValueError(
            "Collection verification failed. "
            "The collection does not match chunks.json."
        )

    if not chunks:
        return

    sample = collection.get(

        limit=1,

        include=["embeddings"]
    )

    embeddings = sample["embeddings"]

    if embeddings is None or len(embeddings) == 0:

        raise ValueError(
            "No stored embedding found."
        )

    dimension = len(embeddings[0])

    print(f"Embedding dimension: {dimension}")

    if dimension != EMBEDDING_DIMENSION:

        raise ValueError(
            "Incorrect embedding dimension."
        )

    print("Collection verified successfully.")


# ============================================================
# 11. TEST SEMANTIC RETRIEVAL
# ============================================================

def test_retrieval(collection, model):

    questions = [

        "What are the minimum credit requirements "
        "for a four-year undergraduate programme?",

        "What is the minimum CGPA required "
        "for the award of a degree?",

        "What are the degree requirements "
        "for engineering students?"
    ]

    print("\n" + "=" * 65)

    print("SEMANTIC RETRIEVAL TEST")

    print("=" * 65)

    for question in questions:

        query_embedding = model.encode(

            question,

            normalize_embeddings=True,

            show_progress_bar=False
        )

        results = collection.query(

            query_embeddings=[
                query_embedding.tolist()
            ],

            n_results=min(
                3,
                collection.count()
            ),

            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        print("\nQuestion:", question)

        for index, (document, metadata, distance) in enumerate(

            zip(

                results["documents"][0],

                results["metadatas"][0],

                results["distances"][0]
            ),

            start=1
        ):

            print("\n" + "-" * 50)

            print(f"Rank: {index}")

            print(
                f"Source: {metadata.get('source')}"
            )

            print(
                f"Page: {metadata.get('page')}"
            )

            print(
                f"Cosine Similarity: "
                f"{1 - distance:.4f}"
            )

            print("\nContent:")

            print(document[:500])


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("GITAM COLLEGE KNOWLEDGE ASSISTANT")

    print("EMBEDDING GENERATION PIPELINE")

    print("=" * 65)

    # Load saved chunks
    # No PDF extraction or OCR required

    chunks = load_chunks()

    # Load embedding model

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    print(f"Model: {MODEL_NAME}")

    print(
        "Embedding dimension:",
        model.get_sentence_embedding_dimension()
    )

    print(
        "Maximum token length:",
        model.max_seq_length
    )

    # Validate input chunks

    validate_chunks(chunks, model)

    # Separate document categories

    grouped_chunks = separate_chunks(
        chunks
    )

    # Connect to new database

    client = connect_database()

    collections = {}

    total_stored = 0

    # Generate embeddings for each collection

    for category, collection_name in COLLECTION_NAMES.items():

        category_chunks = grouped_chunks.get(
            category,
            []
        )

        collection = get_collection(
            client,
            collection_name
        )

        collections[category] = collection

        store_embeddings(

            collection,

            category_chunks,

            model
        )

        verify_collection(
            collection,
            category_chunks
        )

        total_stored += collection.count()

    # Final verification

    print("\n" + "=" * 65)

    print("FINAL EMBEDDING SUMMARY")

    print("=" * 65)

    print(f"Total input chunks: {len(chunks)}")

    print(f"Total stored embeddings: {total_stored}")

    print(
        f"Embedding dimension: "
        f"{EMBEDDING_DIMENSION}"
    )

    for category, collection in collections.items():

        print(
            f"{category}: {collection.count()}"
        )

    if total_stored != len(chunks):

        raise ValueError(
            "Total embedding count mismatch."
        )

    print("\nAll records verified successfully.")

    print("Original vector_db remains unchanged.")

    # Test only academic documents

    academic_collection = collections["academic"]

    if academic_collection.count() > 0:

        test_retrieval(
            academic_collection,
            model
        )

    print("\nEmbedding pipeline completed.")


if __name__ == "__main__":

    main()
