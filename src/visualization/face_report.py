import cv2
import matplotlib.pyplot as plt

from src.config import (
    FACES_SAMPLE_DIR,
    OUTPUT_DETECTED_FACES_DIR,
    OUTPUT_CROPPED_FACES_DIR,
    OUTPUT_NORMALIZED_FACES_DIR,
    OUTPUT_FIGURES_DIR,
    SELECTED_IDENTITIES,
)


def read_rgb(path):
    image_bgr = cv2.imread(str(path))

    if image_bgr is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {path}")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def get_first_image(identity, folder):
    identity_dir = folder / identity
    images = sorted(identity_dir.glob("*.jpg"))

    if not images:
        raise FileNotFoundError(f"No hay imágenes para {identity} en {identity_dir}")

    return images[0]


def create_face_pipeline_figure():
    OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows = len(SELECTED_IDENTITIES)
    cols = 4

    fig, axes = plt.subplots(rows, cols, figsize=(14, 10))

    column_titles = [
        "Imagen original",
        "Rostro detectado",
        "Rostro recortado",
        "Rostro normalizado",
    ]

    for col, title in enumerate(column_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight="bold")

    for row, identity in enumerate(SELECTED_IDENTITIES):
        original_path = get_first_image(identity, FACES_SAMPLE_DIR)
        detected_path = OUTPUT_DETECTED_FACES_DIR / identity / original_path.name
        cropped_path = OUTPUT_CROPPED_FACES_DIR / identity / original_path.name
        normalized_path = OUTPUT_NORMALIZED_FACES_DIR / identity / original_path.name

        paths = [
            original_path,
            detected_path,
            cropped_path,
            normalized_path,
        ]

        for col, path in enumerate(paths):
            image_rgb = read_rgb(path)
            axes[row, col].imshow(image_rgb)
            axes[row, col].axis("off")

        axes[row, 0].set_ylabel(identity, fontsize=11, fontweight="bold")

    plt.tight_layout()

    output_path = OUTPUT_FIGURES_DIR / "face_pipeline_examples.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada en: {output_path}")


if __name__ == "__main__":
    create_face_pipeline_figure()