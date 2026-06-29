from pathlib import Path

# ==========================================================
# RUTA RAÍZ DEL PROYECTO
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ==========================================================
# DATASET DE RECONOCIMIENTO FACIAL
# ==========================================================

FACES_DATASET_DIR = PROJECT_ROOT / "datasets" / "faces"

FACES_RAW_DIR = FACES_DATASET_DIR / "raw"
FACES_PROCESSED_DIR = FACES_DATASET_DIR / "processed"
FACES_SAMPLE_DIR = FACES_DATASET_DIR / "sample"

# ==========================================================
# DATASET DE TRACKING
# ==========================================================

VIDEOS_DATASET_DIR = PROJECT_ROOT / "datasets" / "videos"

VIDEOS_RAW_DIR = VIDEOS_DATASET_DIR / "raw"
VIDEOS_PROCESSED_DIR = VIDEOS_DATASET_DIR / "processed"

# ==========================================================
# OUTPUTS
# ==========================================================

OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# ---------- Reconocimiento facial ----------

OUTPUT_FACES_DIR = OUTPUTS_DIR / "faces"

OUTPUT_DETECTED_FACES_DIR = OUTPUT_FACES_DIR / "detected"
OUTPUT_CROPPED_FACES_DIR = OUTPUT_FACES_DIR / "cropped"
OUTPUT_NORMALIZED_FACES_DIR = OUTPUT_FACES_DIR / "normalized"

OUTPUT_EMBEDDINGS_DIR = OUTPUTS_DIR / "embeddings"

# ---------- Tracking ----------

OUTPUT_TRACKING_DIR = OUTPUTS_DIR / "tracking"

OUTPUT_TRACKING_FRAMES_DIR = OUTPUT_TRACKING_DIR / "frames"
OUTPUT_TRACKING_DETECTIONS_DIR = OUTPUT_TRACKING_DIR / "detections"
OUTPUT_TRACKING_VIDEOS_DIR = OUTPUT_TRACKING_DIR / "videos"

# ---------- Figuras para el reporte ----------

OUTPUT_FIGURES_DIR = OUTPUTS_DIR / "figures"

# ==========================================================
# RECONOCIMIENTO FACIAL
# ==========================================================

# Personas seleccionadas para el experimento
SELECTED_IDENTITIES = [
    "Brad Pitt",
    "Jennifer Lawrence",
    "Leonardo DiCaprio",
]

# Número máximo de imágenes por identidad
MAX_IMAGES_PER_IDENTITY = 20

# Tamaño del rostro normalizado
FACE_IMAGE_SIZE = (160, 160)

# ==========================================================
# TRACKING
# ==========================================================

# Número máximo de frames para trabajar
TRACKING_MAX_FRAMES = 150

# Modelo YOLO
YOLO_MODEL_NAME = "yolov8n.pt"

# Clase "person" en COCO
PERSON_CLASS_ID = 0

# ==========================================================
# VISUALIZACIÓN
# ==========================================================

FIGURE_DPI = 300

# ==========================================================
# RANDOM SEED
# ==========================================================

RANDOM_SEED = 42