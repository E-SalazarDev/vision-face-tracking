import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_distances

from src.config import (
    OUTPUT_NORMALIZED_FACES_DIR,
    OUTPUT_EMBEDDINGS_DIR,
    OUTPUT_FIGURES_DIR,
)


def image_to_embedding(image_path):
    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = image_rgb.astype(np.float32) / 255.0

    embedding = image_rgb.flatten()

    norm = np.linalg.norm(embedding)

    if norm == 0:
        return embedding

    return embedding / norm


def build_embeddings_dataset():
    OUTPUT_EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    embeddings = []

    image_paths = sorted(OUTPUT_NORMALIZED_FACES_DIR.rglob("*.jpg"))

    for image_path in tqdm(image_paths, desc="Generando embeddings"):
        identity = image_path.parent.name
        embedding = image_to_embedding(image_path)

        records.append(
            {
                "identity": identity,
                "image_name": image_path.name,
                "image_path": str(image_path),
            }
        )

        embeddings.append(embedding)

    embeddings = np.array(embeddings)
    metadata = pd.DataFrame(records)

    np.save(OUTPUT_EMBEDDINGS_DIR / "face_embeddings.npy", embeddings)
    metadata.to_csv(OUTPUT_EMBEDDINGS_DIR / "face_embeddings_metadata.csv", index=False)

    print("Embeddings guardados correctamente.")
    print(f"Total de embeddings: {len(embeddings)}")
    print(f"Dimensión de cada embedding: {embeddings.shape[1]}")


def compare_example_faces():
    embeddings = np.load(OUTPUT_EMBEDDINGS_DIR / "face_embeddings.npy")
    metadata = pd.read_csv(OUTPUT_EMBEDDINGS_DIR / "face_embeddings_metadata.csv")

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

    output_path = OUTPUT_EMBEDDINGS_DIR / "face_similarity_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\nPares más similares:")
    print(results_df.head(10))

    print("\nPares menos similares:")
    print(results_df.tail(10))

    print(f"\nResultados guardados en: {output_path}")


if __name__ == "__main__":
    build_embeddings_dataset()
    compare_example_faces()