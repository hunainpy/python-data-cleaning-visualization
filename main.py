import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tkinter import Tk, filedialog


REQUIRED_COLUMNS = ["group", "label", "p"]
VALID_LABELS = [0, 1]
FIGURE_SIZE = (10, 6)
DPI = 300


def select_dataset():
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    file_path = filedialog.askopenfilename(
        title="Select CSV Dataset",
        filetypes=[("CSV Files", "*.csv")]
    )

    root.destroy()

    if not file_path:
        raise FileNotFoundError("No dataset selected.")

    return file_path


def load_dataset(file_path):
    print("\n[INFO] Loading dataset...")

    df = pd.read_csv(file_path)

    print(f"[INFO] Original records: {len(df):,}")
    print(f"[INFO] Original columns: {len(df.columns)}")

    return df


def clean_dataset(df):
    print("\n[INFO] Cleaning dataset...")

    original_rows = len(df)

    df.columns = df.columns.str.strip().str.lower()

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["group"] = (
        df["group"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    df["label"] = pd.to_numeric(
        df["label"], errors="coerce"
    )

    df["p"] = pd.to_numeric(
        df["p"], errors="coerce"
    )

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df[df["label"].isin(VALID_LABELS)]
    df = df[df["p"].between(0, 1)]
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates()
    df = df.reset_index(drop=True)

    removed_rows = original_rows - len(df)

    print("[SUCCESS] Data cleaning completed.")
    print(f"[INFO] Original rows: {original_rows:,}")
    print(f"[INFO] Clean rows: {len(df):,}")
    print(f"[INFO] Removed rows: {removed_rows:,}")

    return df


def save_dataset(df, folder_path):
    output_path = os.path.join(
        folder_path,
        "cleaned_dataset.csv"
    )

    df.to_csv(output_path, index=False)

    print(f"\n[SUCCESS] Dataset saved: {output_path}")

    return output_path


def create_visualizations(df, folder_path):
    print("\n[INFO] Creating visualizations...")

    graph_folder = os.path.join(
        folder_path,
        "graphs"
    )

    os.makedirs(graph_folder, exist_ok=True)

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=FIGURE_SIZE)

    ax = sns.countplot(
        data=df,
        x="label",
        hue="label",
        palette="viridis",
        legend=False
    )

    ax.set_title(
        "Label Distribution",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Label")
    ax.set_ylabel("Number of Records")

    for container in ax.containers:
        ax.bar_label(container, padding=3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(
            graph_folder,
            "graph1_label_distribution.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()

    plt.figure(figsize=FIGURE_SIZE)

    ax = sns.countplot(
        data=df,
        x="group",
        hue="group",
        order=df["group"].value_counts().index,
        palette="mako",
        legend=False
    )

    ax.set_title(
        "Group Distribution",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Group")
    ax.set_ylabel("Number of Records")

    plt.xticks(rotation=20, ha="right")

    for container in ax.containers:
        ax.bar_label(container, padding=3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(
            graph_folder,
            "graph2_group_distribution.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()

    plt.figure(figsize=FIGURE_SIZE)

    ax = sns.histplot(
        data=df,
        x="p",
        hue="label",
        bins=30,
        kde=True,
        palette="viridis",
        element="step"
    )

    ax.set_title(
        "Probability Score Distribution",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Probability Score")
    ax.set_ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(
        os.path.join(
            graph_folder,
            "graph3_probability_distribution.png"
        ),
        dpi=DPI,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()

    print("[SUCCESS] All visualizations saved.")

    return graph_folder


def generate_report(df):
    print("\n" + "=" * 50)
    print("          DATA CLEANING REPORT")
    print("=" * 50)

    print(f"\nTotal Clean Records: {len(df):,}")

    print("\n--- Dataset Information ---")
    print(df.info())

    print("\n--- Label Distribution ---")
    print(df["label"].value_counts())

    print("\n--- Group Distribution ---")
    print(df["group"].value_counts())

    print("\n--- Probability Statistics ---")
    print(df["p"].describe().round(4))

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    print("\n" + "=" * 50)
    print("       PROCESS COMPLETED SUCCESSFULLY")
    print("=" * 50)


def main():
    try:
        print("=" * 50)
        print("       DATA CLEANING & ANALYSIS TOOL")
        print("=" * 50)

        file_path = select_dataset()
        folder_path = os.path.dirname(file_path)

        df = load_dataset(file_path)
        clean_df = clean_dataset(df)

        if clean_df.empty:
            raise ValueError(
                "No valid records remain after cleaning."
            )

        save_dataset(clean_df, folder_path)

        graph_folder = create_visualizations(
            clean_df,
            folder_path
        )

        generate_report(clean_df)

        print(f"\nCleaned Dataset: {folder_path}")
        print(f"Graphs Folder: {graph_folder}")

    except Exception as error:
        print(f"\n[ERROR] {error}")


if __name__ == "__main__":
    main()
