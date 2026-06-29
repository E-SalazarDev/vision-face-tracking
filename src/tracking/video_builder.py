import cv2
import pandas as pd
from tqdm import tqdm

from src.config import (
    VIDEOS_PROCESSED_DIR,
    OUTPUT_TRACKING_DETECTIONS_DIR,
    OUTPUT_TRACKING_VIDEOS_DIR,
)


def draw_detections(image_bgr, frame_detections):
    output = image_bgr.copy()

    for _, row in frame_detections.iterrows():
        x1, y1, x2, y2 = map(int, [row["x1"], row["y1"], row["x2"], row["y2"]])
        confidence = float(row["confidence"])

        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            output,
            f"person {confidence:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    return output


def draw_tracks(image_bgr, frame_tracks):
    output = image_bgr.copy()

    for _, row in frame_tracks.iterrows():
        x1, y1, x2, y2 = map(int, [row["x1"], row["y1"], row["x2"], row["y2"]])
        track_id = int(row["track_id"])

        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            output,
            f"ID {track_id}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 0),
            2,
        )

    return output


def build_detection_vs_tracking_video(fps=15):
    sample_dir = VIDEOS_PROCESSED_DIR / "sample_sequence"

    detections_path = OUTPUT_TRACKING_DETECTIONS_DIR / "yolo_person_detections.csv"
    tracking_path = OUTPUT_TRACKING_DETECTIONS_DIR / "simple_iou_tracking_results.csv"

    detections_df = pd.read_csv(detections_path)
    tracking_df = pd.read_csv(tracking_path)

    image_paths = sorted(sample_dir.glob("*.jpg"))

    OUTPUT_TRACKING_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    output_video_path = OUTPUT_TRACKING_VIDEOS_DIR / "detection_vs_tracking.mp4"

    video_writer = None

    for frame_index, image_path in enumerate(tqdm(image_paths, desc="Creando video comparativo")):
        image_bgr = cv2.imread(str(image_path))

        if image_bgr is None:
            continue

        frame_detections = detections_df[detections_df["frame_index"] == frame_index]
        frame_tracks = tracking_df[tracking_df["frame_index"] == frame_index]

        detection_view = draw_detections(image_bgr, frame_detections)
        tracking_view = draw_tracks(image_bgr, frame_tracks)

        combined = cv2.hconcat([detection_view, tracking_view])

        cv2.putText(
            combined,
            "YOLO detections",
            (30, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            combined,
            "Simple IoU Tracking",
            (image_bgr.shape[1] + 30, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 0, 0),
            2,
        )

        if video_writer is None:
            height, width = combined.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                str(output_video_path),
                fourcc,
                fps,
                (width, height),
            )

        video_writer.write(combined)

    if video_writer is not None:
        video_writer.release()

    print(f"Video comparativo guardado en: {output_video_path}")


if __name__ == "__main__":
    build_detection_vs_tracking_video()