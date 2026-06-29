# Vision Face Tracking

Proyecto de visión computacional para integrar reconocimiento facial y seguimiento de personas en video.

## Objetivo

Implementar un prototipo capaz de:

- Detectar rostros.
- Recortar y normalizar imágenes faciales.
- Generar embeddings con FaceNet.
- Comparar similitud facial mediante distancia coseno.
- Detectar personas en video usando YOLOv8.
- Asignar identificadores mediante tracking basado en IoU.
- Analizar continuidad, errores y limitaciones técnicas.

## Datasets

- Celebrity Face Image Dataset.
- SportsMOT.

Por tamaño, los datasets no se suben al repositorio.


## Ejecución

- python -m venv .venv
- .\.venv\Scripts\Activate.ps1
- pip install -r requirements.txt

## Ejecutar pipeline completo:

python run_pipeline.py

## Ejecutar pipeline completo:

explorer outputs\figures
explorer outputs\tracking\videos

## Estructura

```text
datasets/
outputs/
src/
notebooks/
report/
docs/
