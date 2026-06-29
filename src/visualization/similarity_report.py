import pandas as pd
import matplotlib.pyplot as plt

from src.config import OUTPUT_EMBEDDINGS_DIR, OUTPUT_FIGURES_DIR


def create_similarity_distribution_figure():
    OUTPUT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT_EMBEDDINGS_DIR / "face_similarity_results.csv"
    df = pd.read_csv(results_path)

    same = df[df["same_identity"] == True]["cosine_distance"]
    different = df[df["same_identity"] == False]["cosine_distance"]

    plt.figure(figsize=(10, 6))

    plt.hist(same, bins=30, alpha=0.7, label="Misma identidad")
    plt.hist(different, bins=30, alpha=0.7, label="Identidades distintas")

    plt.title("Distribución de distancias coseno entre embeddings faciales")
    plt.xlabel("Distancia coseno")
    plt.ylabel("Frecuencia")
    plt.legend()
    plt.grid(True, alpha=0.3)

    output_path = OUTPUT_FIGURES_DIR / "face_similarity_distribution.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada en: {output_path}")


def create_similarity_summary_table():
    results_path = OUTPUT_EMBEDDINGS_DIR / "face_similarity_results.csv"
    df = pd.read_csv(results_path)

    summary = df.groupby("same_identity")["cosine_distance"].agg(
        ["count", "mean", "std", "min", "max"]
    )

    summary_path = OUTPUT_EMBEDDINGS_DIR / "face_similarity_summary.csv"
    summary.to_csv(summary_path)

    print("\nResumen estadístico:")
    print(summary)

    print(f"\nTabla guardada en: {summary_path}")


if __name__ == "__main__":
    create_similarity_distribution_figure()
    create_similarity_summary_table()