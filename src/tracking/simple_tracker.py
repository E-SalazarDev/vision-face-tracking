import cv2
import pandas as pd
from tqdm import tqdm

from src.config import (
    VIDEOS_PROCESSED_DIR,
    OUTPUT_TRACKING_DETECTIONS_DIR,
    OUTPUT_TRACKING_VIDEOS_DIR,
)


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - inter_area

    if union == 0:
        return 0.0

    return inter_area / union


class SimpleIoUTracker:
    def __init__(self, iou_threshold=0.3, max_missing_frames=8):
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames
        self.next_track_id = 1
        self.tracks = {}

    def update(self, detections):
        assigned_tracks = set()
        assigned_detections = set()
        results = []

        track_items = list(self.tracks.items())

        for det_idx, detection in enumerate(detections):
            best_track_id = None
            best_iou = 0.0

            det_box = detection["box"]

            for track_id, track in track_items:
                if track_id in assigned_tracks:
                    continue

                iou = compute_iou(det_box, track["box"])

                if iou > best_iou:
                    best_iou = iou
                    best_track_id = track_id

            if best_track_id is not None and best_iou >= self.iou_threshold:
                self.tracks[best_track_id]["box"] = det_box
                self.tracks[best_track_id]["missing"] = 0

                assigned_tracks.add(best_track_id)
                assigned_detections.add(det_idx)

                results.append(
                    {
                        **detection,
                        "track_id": best_track_id,
                        "matched_iou": best_iou,
                    }
                )

        for det_idx, detection in enumerate(detections):
            if det_idx in assigned_detections:
                continue

            track_id = self.next_track_id
            self.next_track_id += 1

            self.tracks[track_id] = {
                "box": detection["box"],
                "missing": 0,
            }

            results.append(
                {
                    **detection,
                    "track_id": track_id,
                    "matched_iou": 0.0,
                }
            )

        for track_id in list(self.tracks.keys()):
            if track_id not in assigned_tracks:
                self.tracks[track_id]["missing"] += 1

            if self.tracks[track_id]["missing"] > self.max_missing_frames:
                del self.tracks[track_id]

        return results


def draw_tracks(image_bgr, tracked_detections):
    output = image_bgr.copy()

    for det in tracked_detections:
        x1, y1, x2, y2 = det["box"]
        track_id = det["track_id"]
        confidence = det["confidence"]

        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 0), 2)

        cv2.putText(
            output,
            f"ID {track_id} | {confidence:.2f}",
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )

    return output


def run_simple_tracking():
    sample_dir = VIDEOS_PROCESSED_DIR / "sample_sequence"
    detections_path = OUTPUT_TRACKING_DETECTIONS_DIR / "yolo_person_detections.csv"

    if not detections_path.exists():
        raise FileNotFoundError(f"No existe el archivo de detecciones: {detections_path}")

    OUTPUT_TRACKING_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    detections_df = pd.read_csv(detections_path)

    image_paths = sorted(sample_dir.glob("*.jpg"))

    tracker = SimpleIoUTracker(
        iou_threshold=0.3,
        max_missing_frames=8,
    )

    tracked_records = []

    video_writer = None
    output_video_path = OUTPUT_TRACKING_VIDEOS_DIR / "simple_iou_tracking.mp4"

    for frame_index, image_path in enumerate(tqdm(image_paths, desc="Aplicando tracking IoU")):
        image_bgr = cv2.imread(str(image_path))

        if image_bgr is None:
            continue

        frame_detections = detections_df[
            detections_df["frame_index"] == frame_index
        ]

        detections = []

        for _, row in frame_detections.iterrows():
            detections.append(
                {
                    "frame_index": frame_index,
                    "frame_name": image_path.name,
                    "box": (
                        int(row["x1"]),
                        int(row["y1"]),
                        int(row["x2"]),
                        int(row["y2"]),
                    ),
                    "confidence": float(row["confidence"]),
                }
            )

        tracked_detections = tracker.update(detections)

        for det in tracked_detections:
            x1, y1, x2, y2 = det["box"]

            tracked_records.append(
                {
                    "frame_index": det["frame_index"],
                    "frame_name": det["frame_name"],
                    "track_id": det["track_id"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "confidence": det["confidence"],
                    "matched_iou": det["matched_iou"],
                }
            )

        annotated = draw_tracks(image_bgr, tracked_detections)

        if video_writer is None:
            height, width = annotated.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(
                str(output_video_path),
                fourcc,
                15,
                (width, height),
            )

        video_writer.write(annotated)

    if video_writer is not None:
        video_writer.release()

    tracked_df = pd.DataFrame(tracked_records)
    output_csv = OUTPUT_TRACKING_DETECTIONS_DIR / "simple_iou_tracking_results.csv"
    tracked_df.to_csv(output_csv, index=False)

    print("\nResumen Tracking IoU")
    print(f"Frames procesados: {len(image_paths)}")
    print(f"Detecciones con ID: {len(tracked_df)}")
    print(f"Tracks únicos generados: {tracked_df['track_id'].nunique()}")
    print(f"CSV guardado en: {output_csv}")
    print(f"Video guardado en: {output_video_path}")


if __name__ == "__main__":
    run_simple_tracking()