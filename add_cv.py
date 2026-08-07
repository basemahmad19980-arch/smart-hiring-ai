import os
import json
import faiss

from json_repair import repair_json

from parser import read_pdf
from normalizer import normalize_cv
from chunker import create_chunks
from embedder import embed


DATA_FOLDER = "data"

INDEX_FILE = os.path.join(DATA_FOLDER, "cv.index")
METADATA_FILE = os.path.join(DATA_FOLDER, "metadata.json")


os.makedirs(DATA_FOLDER, exist_ok=True)



def add_cv(pdf_path):


    filename = os.path.basename(pdf_path)


    print("Reading PDF...")
    text = read_pdf(pdf_path)


    if not text.strip():
        return "Empty PDF"


    print("Normalizing...")
    normalized = normalize_cv(text)


    normalized = repair_json(normalized)



    print("Creating chunks...")

    chunks = create_chunks(normalized)



    texts = []

    new_metadata = []


    for i, chunk in enumerate(chunks):

        texts.append(
            chunk["text"]
        )


        new_metadata.append({

            "file": filename,

            "chunk_id": i,

            "section": chunk["section"],

            "text": chunk["text"]

        })



    print("Embedding...")


    vectors = embed(texts)



    # =====================
    # Load old database
    # =====================


    if os.path.exists(INDEX_FILE):

        index = faiss.read_index(
            INDEX_FILE
        )

        with open(
            METADATA_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            metadata = json.load(f)


    else:

        dimension = vectors.shape[1]

        index = faiss.IndexFlatIP(
            dimension
        )

        metadata = []



    # =====================
    # ADD new CV
    # =====================


    index.add(
        vectors
    )


    metadata.extend(
        new_metadata
    )



    # =====================
    # SAVE forever
    # =====================


    faiss.write_index(
        index,
        INDEX_FILE
    )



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


    return f"""
CV added successfully

File:
{filename}

Chunks:
{len(chunks)}

Total vectors:
{index.ntotal}
"""