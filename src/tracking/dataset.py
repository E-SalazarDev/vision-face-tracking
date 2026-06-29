from pathlib import Path
import shutil

from src.config import (
    VIDEOS_RAW_DIR,
    VIDEOS_PROCESSED_DIR,
    TRACKING_MAX_FRAMES,
)


IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


def find_image_sequences():
    sequence_dirs = []

    for path in VIDEOS_RAW_DIR.rglob("*"):
        if path.is_dir():
            images = [
                file
                for file in path.iterdir()
                if file.suffix.lower() in IMAGE_EXTENSIONS
            ]

            if len(images) >= 10:
                sequence_dirs.append(path)

    return sequence_dirs


def prepare_tracking_sample():
    VIDEOS_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    sequences = find_image_sequences()

    if not sequences:
        raise RuntimeError("No se encontraron secuencias de imágenes en SportsMOT.")

    source_sequence = sorted(sequences, key=lambda p: len(list(p.iterdir())), reverse=True)[0]

    target_sequence = VIDEOS_PROCESSED_DIR / "sample_sequence"
    target_sequence.mkdir(parents=True, exist_ok=True)

    images = sorted(
        [
            file
            for file in source_sequence.iterdir()
            if file.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )

    selected_images = images[:TRACKING_MAX_FRAMES]

    for image_path in selected_images:
        shutil.copy2(image_path, target_sequence / image_path.name)

    print(f"Secuencia origen: {source_sequence}")
    print(f"Frames copiados: {len(selected_images)}")
    print(f"Secuencia destino: {target_sequence}")


if __name__ == "__main__":
    prepare_tracking_sample()