import numpy as np
import pandas as pd
from tqdm import tqdm
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_distances

from src.config import (
    OUTPUT_NORMALIZED_FACES_DIR,
    OUTPUT_EMBEDDINGS_DIR,
)


MODEL_NAME = "Facenet"


def generate_deepface_embedding(image_path):
    result = DeepFace.represent(
        img_path=str(image_path),
        model_name=MODEL_NAME,
        enforce_detection=False,
    )

    embedding = np.array(result[0]["embedding"], dtype=np.float32)

    norm = np.linalg.norm(embedding)

    if norm == 0:
        return embedding

    return embedding / norm


def build_deepface_embeddings_dataset():
    OUTPUT_EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    embeddings = []

    image_paths = sorted(OUTPUT_NORMALIZED_FACES_DIR.rglob("*.jpg"))

    for image_path in tqdm(image_paths, desc="Generando embeddings FaceNet"):
        identity = image_path.parent.name

        try:
            embedding = generate_deepface_embedding(image_path)
        except Exception as error:
            print(f"Error con {image_path}: {error}")
            continue

        records.append(
            {
                "identity": identity,
                "image_name": image_path.name,
                "image_path": str(image_path),
                "model": MODEL_NAME,
            }
        )

        embeddings.append(embedding)

    embeddings = np.array(embeddings)
    metadata = pd.DataFrame(records)

    np.save(OUTPUT_EMBEDDINGS_DIR / "facenet_embeddings.npy", embeddings)
    metadata.to_csv(
        OUTPUT_EMBEDDINGS_DIR / "facenet_embeddings_metadata.csv",
        index=False,
    )

    print("Embeddings FaceNet guardados correctamente.")
    print(f"Total de embeddings: {len(embeddings)}")
    print(f"Dimensión de cada embedding: {embeddings.shape[1]}")


def compare_facenet_embeddings():
    embeddings = np.load(OUTPUT_EMBEDDINGS_DIR / "facenet_embeddings.npy")
    metadata = pd.read_csv(OUTPUT_EMBEDDINGS_DIR / "facenet_embeddings_metadata.csv")

    distances = cosine_distances(embeddings)

    results = []

    for i in range(len(metadata)):
        for j in range(i + 1, len(metadata)):
            same_identity = metadata.iloc[i]["identity"] == metadata.iloc[j]["identity"]

            results.append(
                {
                    "image_1": metadata.iloc[i]["image_name"],
                    "identity_1": metadata.iloc[i]["identity"],
                    "image_2": metadata.iloc[j]["image_name"],
                    "identity_2": metadata.iloc[j]["identity"],
                    "same_identity": same_identity,
                    "cosine_distance": distances[i, j],
                }
            )

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("cosine_distance")

    output_path = OUTPUT_EMBEDDINGS_DIR / "facenet_similarity_results.csv"
    results_df.to_csv(output_path, index=False)

    summary = results_df.groupby("same_identity")["cosine_distance"].agg(
        ["count", "mean", "std", "min", "max"]
    )

    summary_path = OUTPUT_EMBEDDINGS_DIR / "facenet_similarity_summary.csv"
    summary.to_csv(summary_path)

    print("\nPares más similares con FaceNet:")
    print(results_df.head(10))

    print("\nPares menos similares con FaceNet:")
    print(results_df.tail(10))

    print("\nResumen FaceNet:")
    print(summary)

    print(f"\nResultados guardados en: {output_path}")
    print(f"Resumen guardado en: {summary_path}")


if __name__ == "__main__":
    build_deepface_embeddings_dataset()
    compare_facenet_embeddings()