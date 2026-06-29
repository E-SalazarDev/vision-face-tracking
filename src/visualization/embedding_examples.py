import cv2
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    OUTPUT_EMBEDDINGS_DIR,
    OUTPUT_NORMALIZED_FACES_DIR,
    OUTPUT_FIGURES_DIR,
)


def read_rgb(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"No se pudo leer: {image_path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def find_image_path(identity, image_name):
    return OUTPUT_NORMALIZED_FACES_DIR / identity / image_name


def create_embedding_examples_figure():
    OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(OUTPUT_EMBEDDINGS_DIR / "face_similarity_results.csv")

    closest_same = df[df["same_identity"] == True].sort_values("cosine_distance").iloc[0]
    closest_different = df[df["same_identity"] == False].sort_values("cosine_distance").iloc[0]
    farthest_same = df[df["same_identity"] == True].sort_values("cosine_distance", ascending=False).iloc[0]

    examples = [
        ("Misma identidad más similar", closest_same),
        ("Identidades distintas más similares", closest_different),
        ("Misma identidad menos similar", farthest_same),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(8, 12))

    for row, (title, item) in enumerate(examples):
        path_1 = find_image_path(item["identity_1"], item["image_1"])
        path_2 = find_image_path(item["identity_2"], item["image_2"])

        image_1 = read_rgb(path_1)
        image_2 = read_rgb(path_2)

        axes[row, 0].imshow(image_1)
        axes[row, 1].imshow(image_2)

        axes[row, 0].axis("off")
        axes[row, 1].axis("off")

        axes[row, 0].set_title(f'{item["identity_1"]}\n{item["image_1"]}')
        axes[row, 1].set_title(f'{item["identity_2"]}\n{item["image_2"]}')

        fig.text(
            0.5,
            0.89 - row * 0.31,
            f"{title} | Distancia coseno: {item['cosine_distance']:.4f}",
            ha="center",
            fontsize=12,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    output_path = OUTPUT_FIGURES_DIR / "embedding_similarity_examples.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada en: {output_path}")


if __name__ == "__main__":
    create_embedding_examples_figure()