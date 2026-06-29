import shutil
from pathlib import Path

from src.config import (
    FACES_RAW_DIR,
    FACES_SAMPLE_DIR,
    SELECTED_IDENTITIES,
    MAX_IMAGES_PER_IDENTITY,
)


def find_identity_folder(identity_name: str) -> Path | None:
    """
    Busca una carpeta dentro del dataset raw que coincida con el nombre de la identidad.
    """

    for path in FACES_RAW_DIR.rglob("*"):
        if path.is_dir() and path.name.lower() == identity_name.lower():
            return path

    return None


def create_face_sample_dataset() -> None:
    """
    subconjunto reducido del dataset de rostros.

    """

    FACES_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    for identity in SELECTED_IDENTITIES:
        source_folder = find_identity_folder(identity)

        if source_folder is None:
            print(f"No se encontró la carpeta para: {identity}")
            continue

        target_folder = FACES_SAMPLE_DIR / identity
        target_folder.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(
            [
                path
                for path in source_folder.iterdir()
                if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
            ]
        )

        selected_images = image_paths[:MAX_IMAGES_PER_IDENTITY]

        for image_path in selected_images:
            shutil.copy2(image_path, target_folder / image_path.name)

        print(f"{identity}: {len(selected_images)} imágenes copiadas.")


if __name__ == "__main__":
    create_face_sample_dataset()