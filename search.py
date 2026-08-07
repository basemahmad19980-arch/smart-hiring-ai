import os
import json
import faiss

from embedder import embed_one


# =========================
# Settings
# =========================

INDEX_FILE = "data/cv.index"
METADATA_FILE = "data/metadata.json"


# =========================
# Load database
# =========================

index = faiss.read_index(INDEX_FILE)


with open(
    METADATA_FILE,
    "r",
    encoding="utf-8"
) as f:
    metadata = json.load(f)



# =========================
# Search function
# =========================

def search(query, k=5):

    query_vector = embed_one(query)

    query_vector = query_vector.reshape(1, -1)


    distances, indexes = index.search(
        query_vector,
        k
    )


    results = []


    for i, idx in enumerate(indexes[0]):

        if idx == -1:
            continue


        results.append({

            "score": float(distances[0][i]),

            "file": metadata[idx]["file"],

            "section": metadata[idx]["section"],

            "text": metadata[idx]["text"]

        })


    return results



# =========================
# Test
# =========================

if __name__ == "__main__":


    question = input(
        "Enter your question: "
    )


    results = search(question)


    print("\nResults:")
    print("====================")


    for r in results:

        print("\nCandidate file:",
              r["file"])

        print("Section:",
              r["section"])

        print("Score:",
              r["score"])

        print("Content:")

        print(
            r["text"][:500]
        )

        print("--------------------")