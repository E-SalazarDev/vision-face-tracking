import cv2
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO

from src.config import (
    VIDEOS_PROCESSED_DIR,
    OUTPUT_TRACKING_DETECTIONS_DIR,
    OUTPUT_TRACKING_FRAMES_DIR,
    YOLO_MODEL_NAME,
    PERSON_CLASS_ID,
)


def load_yolo_model():
    model = YOLO(YOLO_MODEL_NAME)
    return model


def detect_people_in_sample_sequence(confidence_threshold=0.35):
    sample_dir = VIDEOS_PROCESSED_DIR / "sample_sequence"

    if not sample_dir.exists():
        raise FileNotFoundError(f"No existe la secuencia: {sample_dir}")

    OUTPUT_TRACKING_DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_TRACKING_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    model = load_yolo_model()

    image_paths = sorted(sample_dir.glob("*.jpg"))

    detections_records = []

    for frame_index, image_path in enumerate(tqdm(image_paths, desc="Detectando personas")):
        image_bgr = cv2.imread(str(image_path))

        if image_bgr is None:
            continue

        results = model.predict(
            source=image_bgr,
            conf=confidence_threshold,
            verbose=False,
        )[0]

        annotated_image = image_bgr.copy()

        if results.boxes is not None:
            for box in results.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                if class_id != PERSON_CLASS_ID:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                detections_records.append(
                    {
                        "frame_index": frame_index,
                        "frame_name": image_path.name,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "confidence": confidence,
                    }
                )

                cv2.rectangle(
                    annotated_image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    annotated_image,
                    f"person {confidence:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        output_image_path = OUTPUT_TRACKING_FRAMES_DIR / image_path.name
        cv2.imwrite(str(output_image_path), annotated_image)

    detections_df = pd.DataFrame(detections_records)
    output_csv = OUTPUT_TRACKING_DETECTIONS_DIR / "yolo_person_detections.csv"
    detections_df.to_csv(output_csv, index=False)

    print("\nResumen YOLO")
    print(f"Frames procesados: {len(image_paths)}")
    print(f"Detecciones de personas: {len(detections_df)}")
    print(f"CSV guardado en: {output_csv}")
    print(f"Frames anotados en: {OUTPUT_TRACKING_FRAMES_DIR}")


if __name__ == "__main__":
    detect_people_in_sample_sequence()