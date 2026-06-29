import cv2
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.config import (
    OUTPUT_EMBEDDINGS_DIR,
    OUTPUT_NORMALIZED_FACES_DIR,
    OUTPUT_FIGURES_DIR,
)


def read_rgb(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"No se pudo leer: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def get_image_path(identity, image_name):
    return OUTPUT_NORMALIZED_FACES_DIR / identity / image_name


def add_section_box(fig, y, height, edge_color, face_color):
    box = FancyBboxPatch(
        (0.035, y),
        0.93,
        height,
        boxstyle="round,pad=0.012",
        linewidth=1.8,
        edgecolor=edge_color,
        facecolor=face_color,
        transform=fig.transFigure,
        zorder=-1,
    )
    fig.patches.append(box)


def create_facenet_distribution():
    df = pd.read_csv(OUTPUT_EMBEDDINGS_DIR / "facenet_similarity_results.csv")

    same = df[df["same_identity"] == True]["cosine_distance"]
    different = df[df["same_identity"] == False]["cosine_distance"]

    OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.hist(same, bins=30, alpha=0.7, label="Misma identidad")
    plt.hist(different, bins=30, alpha=0.7, label="Identidades distintas")
    plt.title("Distribución de distancias coseno con FaceNet")
    plt.xlabel("Distancia coseno")
    plt.ylabel("Frecuencia")
    plt.legend()
    plt.grid(True, alpha=0.3)

    output_path = OUTPUT_FIGURES_DIR / "facenet_similarity_distribution.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada en: {output_path}")


def create_facenet_examples():
    df = pd.read_csv(OUTPUT_EMBEDDINGS_DIR / "facenet_similarity_results.csv")

    examples = [
        {
            "title": "1. MISMA IDENTIDAD MÁS SIMILAR",
            "color": "#1f7a1f",
            "bg": "#f4fff4",
            "data": df[df["same_identity"] == True].sort_values("cosine_distance").iloc[0],
        },
        {
            "title": "2. IDENTIDADES DISTINTAS MÁS SIMILARES",
            "color": "#1557b0",
            "bg": "#f4f8ff",
            "data": df[df["same_identity"] == False].sort_values("cosine_distance").iloc[0],
        },
        {
            "title": "3. MISMA IDENTIDAD MENOS SIMILAR",
            "color": "#c41414",
            "bg": "#fff5f5",
            "data": df[df["same_identity"] == True]
            .sort_values("cosine_distance", ascending=False)
            .iloc[0],
        },
    ]

    fig = plt.figure(figsize=(11, 16))
    fig.patch.set_facecolor("white")

    fig.text(
        0.5,
        0.975,
        "EJEMPLOS DE SIMILITUD FACIAL USANDO FACENET",
        ha="center",
        va="top",
        fontsize=20,
        fontweight="bold",
        color="#102033",
    )

    section_positions = [
        {"box_y": 0.69, "box_h": 0.25, "title_y": 0.925, "score_y": 0.895, "img_y": 0.715},
        {"box_y": 0.385, "box_h": 0.25, "title_y": 0.62, "score_y": 0.59, "img_y": 0.41},
        {"box_y": 0.08, "box_h": 0.25, "title_y": 0.315, "score_y": 0.285, "img_y": 0.105},
    ]

    for example, pos in zip(examples, section_positions):
        item = example["data"]

        add_section_box(
            fig,
            y=pos["box_y"],
            height=pos["box_h"],
            edge_color=example["color"],
            face_color=example["bg"],
        )

        fig.text(
            0.5,
            pos["title_y"],
            example["title"],
            ha="center",
            va="center",
            fontsize=17,
            fontweight="bold",
            color=example["color"],
        )

        fig.text(
            0.5,
            pos["score_y"],
            f"Distancia coseno: {item['cosine_distance']:.4f}",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="black",
        )

        left_title_x = 0.27
        right_title_x = 0.73
        title_y = pos["score_y"] - 0.04

        fig.text(
            left_title_x,
            title_y,
            f'{item["identity_1"]}\n{item["image_1"]}',
            ha="center",
            va="center",
            fontsize=12,
            color="black",
        )

        fig.text(
            right_title_x,
            title_y,
            f'{item["identity_2"]}\n{item["image_2"]}',
            ha="center",
            va="center",
            fontsize=12,
            color="black",
        )

        img_1 = read_rgb(get_image_path(item["identity_1"], item["image_1"]))
        img_2 = read_rgb(get_image_path(item["identity_2"], item["image_2"]))

        ax1 = fig.add_axes([0.09, pos["img_y"], 0.34, 0.17])
        ax2 = fig.add_axes([0.57, pos["img_y"], 0.34, 0.17])

        ax1.imshow(img_1)
        ax2.imshow(img_2)

        ax1.axis("off")
        ax2.axis("off")

    add_section_box(
        fig,
        y=0.015,
        height=0.045,
        edge_color="#d99a00",
        face_color="#fff8e6",
    )

    fig.text(
        0.5,
        0.038,
        "Nota: distancias coseno más cercanas a 0 indican mayor similitud. "
        "Distancias más altas indican menor similitud.",
        ha="center",
        va="center",
        fontsize=11,
        color="black",
    )

    output_path = OUTPUT_FIGURES_DIR / "facenet_similarity_examples.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada en: {output_path}")


if __name__ == "__main__":
    create_facenet_distribution()
    create_facenet_examples()