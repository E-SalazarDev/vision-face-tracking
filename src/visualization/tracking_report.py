import cv2
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    VIDEOS_PROCESSED_DIR,
    OUTPUT_TRACKING_DETECTIONS_DIR,
    OUTPUT_FIGURES_DIR,
)


def save_frame_examples():
    tracking_path = OUTPUT_TRACKING_DETECTIONS_DIR / "simple_iou_tracking_results.csv"
    df = pd.read_csv(tracking_path)

    sample_dir = VIDEOS_PROCESSED_DIR / "sample_sequence"
    OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    selected_frames = [0, 25, 50, 100, 149]

    fig, axes = plt.subplots(1, len(selected_frames), figsize=(20, 5))

    for idx, frame_index in enumerate(selected_frames):
        frame_df = df[df["frame_index"] == frame_index]
        frame_name = frame_df.iloc[0]["frame_name"] if len(frame_df) > 0 else None

        if frame_name is None:
            continue

        image_path = sample_dir / frame_name
        image_bgr = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        for _, row in frame_df.iterrows():
            x1, y1, x2, y2 = map(int, [row["x1"], row["y1"], row["x2"], row["y2"]])
            track_id = int(row["track_id"])

            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                image_rgb,
                f"ID {track_id}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
            )

        axes[idx].imshow(image_rgb)
        axes[idx].set_title(f"Frame {frame_index}")
        axes[idx].axis("off")

    plt.tight_layout()

    output_path = OUTPUT_FIGURES_DIR / "tracking_frame_examples.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada en: {output_path}")


def save_tracking_metrics():
    tracking_path = OUTPUT_TRACKING_DETECTIONS_DIR / "simple_iou_tracking_results.csv"
    df = pd.read_csv(tracking_path)

    detections_per_frame = df.groupby("frame_index").size()
    frames_per_track = df.groupby("track_id")["frame_index"].nunique()

    metrics = {
        "total_detections": len(df),
        "total_frames": df["frame_index"].nunique(),
        "unique_tracks": df["track_id"].nunique(),
        "avg_detections_per_frame": detections_per_frame.mean(),
        "max_detections_per_frame": detections_per_frame.max(),
        "avg_frames_per_track": frames_per_track.mean(),
        "max_frames_per_track": frames_per_track.max(),
        "short_tracks_1_to_3_frames": int((frames_per_track <= 3).sum()),
    }

    metrics_df = pd.DataFrame([metrics])

    output_csv = OUTPUT_TRACKING_DETECTIONS_DIR / "tracking_metrics_summary.csv"
    metrics_df.to_csv(output_csv, index=False)

    print("\nResumen de métricas de tracking")
    print(metrics_df.T)

    print(f"\nMétricas guardadas en: {output_csv}")


def save_tracks_duration_figure():
    tracking_path = OUTPUT_TRACKING_DETECTIONS_DIR / "simple_iou_tracking_results.csv"
    df = pd.read_csv(tracking_path)

    frames_per_track = df.groupby("track_id")["frame_index"].nunique()

    plt.figure(figsize=(10, 6))
    plt.hist(frames_per_track, bins=30)
    plt.title("Duración de tracks generados por IoU Tracker")
    plt.xlabel("Número de frames en que aparece el ID")
    plt.ylabel("Cantidad de IDs")
    plt.grid(True, alpha=0.3)

    output_path = OUTPUT_FIGURES_DIR / "tracking_track_duration_distribution.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada en: {output_path}")


if __name__ == "__main__":
    save_frame_examples()
    save_tracking_metrics()
    save_tracks_duration_figure()