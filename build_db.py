import os
import json
import faiss
from json_repair import repair_json
from parser import read_pdf
from normalizer import normalize_cv
from chunker import create_chunks
from embedder import embed


# =========================
# Settings
# =========================

PDF_FOLDER = "cv"

DATA_FOLDER = "data"

INDEX_FILE = os.path.join(DATA_FOLDER, "cv.index")
METADATA_FILE = os.path.join(DATA_FOLDER, "metadata.json")


# =========================
# Create data folder
# =========================

os.makedirs(DATA_FOLDER, exist_ok=True)


# =========================
# Main pipeline
# =========================

all_chunks = []
metadata = []


for filename in os.listdir(PDF_FOLDER):

    if not filename.lower().endswith(".pdf"):
        continue


    pdf_path = os.path.join(PDF_FOLDER, filename)

    print(f"\nProcessing: {filename}")


    # -------------------------
    # 1. Read PDF
    # -------------------------

    text = read_pdf(pdf_path)
    print('***********')
    print(text)
    print('***********')


    if not text.strip():
        print("Empty PDF, skipped")
        continue



    # -------------------------
    # 2. Normalize with LLM
    # -------------------------

    print("Normalizing CV...")

    normalized_cv = normalize_cv(text)
    normalized_cv = repair_json(normalized_cv)


    # -------------------------
    # 3. Create chunks
    # -------------------------

    print("Creating chunks...")
    print(normalized_cv)
    chunks = create_chunks(normalized_cv)



    # -------------------------
    # 4. Store chunks + metadata
    # -------------------------

    for i, chunk in enumerate(chunks):

        all_chunks.append(chunk["text"])


        metadata.append({

            "file": filename,

            "chunk_id": i,

            "section": chunk["section"],

            "text": chunk["text"]

        })



# =========================
# Create embeddings
# =========================

print("\nCreating embeddings...")

embeddings = embed(all_chunks)



# =========================
# Create FAISS index
# =========================

dimension = embeddings.shape[1]


# Inner Product + normalized embeddings
# = cosine similarity

index = faiss.IndexFlatIP(dimension)


index.add(embeddings)



# =========================
# Save FAISS
# =========================

faiss.write_index(
    index,
    INDEX_FILE
)



# =========================
# Save metadata
# =========================

with open(
    METADATA_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        ensure_ascii=False,
        indent=2
    )



print("\n=========================")
print("Database created!")
print("=========================")

print("Vectors:", index.ntotal)

print("Saved:")
print(INDEX_FILE)
print(METADATA_FILE)