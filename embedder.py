import numpy as np

from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"

model = TextEmbedding(model_name=MODEL_NAME)


def embed(texts: list[str]) -> np.ndarray:
    """
    Create normalized embeddings for a list of texts.
    """
    vectors = np.vstack(
        list(
            model.embed(
                texts,
                batch_size=32
            )
        )
    ).astype(np.float32)

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1.0

    return vectors / norms


def embed_one(text: str) -> np.ndarray:
    """
    Create an embedding for a single text.
    """

    return embed([text])[0]
