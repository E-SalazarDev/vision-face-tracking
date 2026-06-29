import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.config import (
    FACES_SAMPLE_DIR,
    OUTPUT_DETECTED_FACES_DIR,
    OUTPUT_CROPPED_FACES_DIR,
    OUTPUT_NORMALIZED_FACES_DIR,
    FACE_IMAGE_SIZE,
)


def get_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise RuntimeError("No se pudo cargar el detector Haar Cascade de OpenCV.")

    return detector


def detect_faces(image_bgr, detector):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )

    return faces


def draw_faces(image_bgr, faces):
    output = image_bgr.copy()

    for (x, y, w, h) in faces:
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return output


def crop_face(image_bgr, face_box, margin=0.25):
    x, y, w, h = face_box

    height, width = image_bgr.shape[:2]

    margin_x = int(w * margin)
    margin_y = int(h * margin)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(width, x + w + margin_x)
    y2 = min(height, y + h + margin_y)

    return image_bgr[y1:y2, x1:x2]


def normalize_face(face_bgr):
    resized = cv2.resize(face_bgr, FACE_IMAGE_SIZE)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0

    return resized, normalized


def process_face_dataset():
    detector = get_face_detector()

    OUTPUT_DETECTED_FACES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CROPPED_FACES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_NORMALIZED_FACES_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = list(FACES_SAMPLE_DIR.rglob("*.jpg"))

    total_images = 0
    detected_images = 0
    missed_images = 0

    for image_path in tqdm(image_paths, desc="Procesando rostros"):
        total_images += 1

        identity = image_path.parent.name

        detected_identity_dir = OUTPUT_DETECTED_FACES_DIR / identity
        cropped_identity_dir = OUTPUT_CROPPED_FACES_DIR / identity
        normalized_identity_dir = OUTPUT_NORMALIZED_FACES_DIR / identity

        detected_identity_dir.mkdir(parents=True, exist_ok=True)
        cropped_identity_dir.mkdir(parents=True, exist_ok=True)
        normalized_identity_dir.mkdir(parents=True, exist_ok=True)

        image_bgr = cv2.imread(str(image_path))

        if image_bgr is None:
            missed_images += 1
            continue

        faces = detect_faces(image_bgr, detector)

        if len(faces) == 0:
            missed_images += 1
            continue

        faces = sorted(faces, key=lambda box: box[2] * box[3], reverse=True)
        main_face = faces[0]

        detected_image = draw_faces(image_bgr, [main_face])
        cropped_face = crop_face(image_bgr, main_face)
        resized_face, normalized_face = normalize_face(cropped_face)

        cv2.imwrite(str(detected_identity_dir / image_path.name), detected_image)
        cv2.imwrite(str(cropped_identity_dir / image_path.name), cropped_face)
        cv2.imwrite(str(normalized_identity_dir / image_path.name), resized_face)

        detected_images += 1

    print("\nResumen de detección facial")
    print(f"Total de imágenes: {total_images}")
    print(f"Rostros detectados: {detected_images}")
    print(f"Rostros no detectados: {missed_images}")

    if total_images > 0:
        detection_rate = detected_images / total_images * 100
        print(f"Tasa de detección: {detection_rate:.2f}%")


if __name__ == "__main__":
    process_face_dataset()