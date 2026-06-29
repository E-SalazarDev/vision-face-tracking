from src.config import (
    OUTPUT_FIGURES_DIR,
    OUTPUT_EMBEDDINGS_DIR,
    OUTPUT_TRACKING_DETECTIONS_DIR,
    OUTPUT_TRACKING_VIDEOS_DIR,
)


REQUIRED_FILES = [
    OUTPUT_FIGURES_DIR / "face_pipeline_examples.png",
    OUTPUT_FIGURES_DIR / "facenet_similarity_distribution.png",
    OUTPUT_FIGURES_DIR / "facenet_similarity_examples.png",
    OUTPUT_FIGURES_DIR / "tracking_frame_examples.png",
    OUTPUT_FIGURES_DIR / "tracking_track_duration_distribution.png",
    OUTPUT_EMBEDDINGS_DIR / "facenet_embeddings.npy",
    OUTPUT_EMBEDDINGS_DIR / "facenet_similarity_results.csv",
    OUTPUT_EMBEDDINGS_DIR / "facenet_similarity_summary.csv",
    OUTPUT_TRACKING_DETECTIONS_DIR / "yolo_person_detections.csv",
    OUTPUT_TRACKING_DETECTIONS_DIR / "simple_iou_tracking_results.csv",
    OUTPUT_TRACKING_DETECTIONS_DIR / "tracking_metrics_summary.csv",
    OUTPUT_TRACKING_VIDEOS_DIR / "simple_iou_tracking.mp4",
    OUTPUT_TRACKING_VIDEOS_DIR / "detection_vs_tracking.mp4",
]


def check_outputs():
    print("\nVerificación de resultados del proyecto\n")

    missing = []

    for file_path in REQUIRED_FILES:
        if file_path.exists():
            print(f"OK  {file_path}")
        else:
            print(f"FALTA  {file_path}")
            missing.append(file_path)

    print("\nResumen")
    print(f"Archivos esperados: {len(REQUIRED_FILES)}")
    print(f"Archivos encontrados: {len(REQUIRED_FILES) - len(missing)}")
    print(f"Archivos faltantes: {len(missing)}")

    if missing:
        print("\nFaltan archivos. Revisa los pasos anteriores.")
    else:
        print("\nTodo está listo para construir el reporte.")


if __name__ == "__main__":
    check_outputs()