from src.face.dataset import create_face_sample_dataset
from src.face.detector import process_face_dataset
from src.face.deepface_embeddings import (
    build_deepface_embeddings_dataset,
    compare_facenet_embeddings,
)
from src.visualization.face_report import create_face_pipeline_figure
from src.visualization.facenet_report import (
    create_facenet_distribution,
    create_facenet_examples,
)
from src.tracking.dataset import prepare_tracking_sample
from src.tracking.yolo_detector import detect_people_in_sample_sequence
from src.tracking.simple_tracker import run_simple_tracking
from src.visualization.tracking_report import (
    save_frame_examples,
    save_tracking_metrics,
    save_tracks_duration_figure,
)
from src.tracking.video_builder import build_detection_vs_tracking_video
from src.utils.check_outputs import check_outputs


def main():
    create_face_sample_dataset()
    process_face_dataset()

    build_deepface_embeddings_dataset()
    compare_facenet_embeddings()

    create_face_pipeline_figure()
    create_facenet_distribution()
    create_facenet_examples()

    prepare_tracking_sample()
    detect_people_in_sample_sequence()
    run_simple_tracking()

    save_frame_examples()
    save_tracking_metrics()
    save_tracks_duration_figure()
    build_detection_vs_tracking_video()

    check_outputs()


if __name__ == "__main__":
    main()