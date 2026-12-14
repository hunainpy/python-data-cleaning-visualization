
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

REQUIRED_COLUMNS = ["group", "label", "p"]
VALID_LABELS = [0, 1]
FIGURE_SIZE = (10, 6)
DPI = 300

st.set_page_config(
    page_title="Data Cleaning & Analysis",
    page_icon="📊",
    layout="wide"
)


def load_dataset(uploaded_file):
    return pd.read_csv(uploaded_file)


def clean_dataset(df):
    df = df.copy()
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

    return df, original_rows, removed_rows


def create_visualizations(df):
    sns.set_theme(style="whitegrid")

    figures = []

    fig1, ax1 = plt.subplots(figsize=FIGURE_SIZE)

    sns.countplot(
        data=df,
        x="label",
        hue="label",
        palette="viridis",
        legend=False,
        ax=ax1
    )

    ax1.set_title("Label Distribution", fontsize=16, fontweight="bold")
    ax1.set_xlabel("Label")
    ax1.set_ylabel("Number of Records")

    for container in ax1.containers:
        ax1.bar_label(container, padding=3)

    fig1.tight_layout()
    figures.append(("Label Distribution", fig1))

    fig2, ax2 = plt.subplots(figsize=FIGURE_SIZE)

    sns.countplot(
        data=df,
        x="group",
        hue="group",
        order=df["group"].value_counts().index,
        palette="mako",
        legend=False,
        ax=ax2
    )

    ax2.set_title("Group Distribution", fontsize=16, fontweight="bold")
    ax2.set_xlabel("Group")
    ax2.set_ylabel("Number of Records")
    ax2.tick_params(axis="x", rotation=20)

    for container in ax2.containers:
        ax2.bar_label(container, padding=3)

    fig2.tight_layout()
    figures.append(("Group Distribution", fig2))

    fig3, ax3 = plt.subplots(figsize=FIGURE_SIZE)

    sns.histplot(
        data=df,
        x="p",
        hue="label",
        bins=30,
        kde=True,
        palette="viridis",
        element="step",
        ax=ax3
    )

    ax3.set_title(
        "Probability Score Distribution",
        fontsize=16,
        fontweight="bold"
    )
    ax3.set_xlabel("Probability Score")
    ax3.set_ylabel("Frequency")

    fig3.tight_layout()
    figures.append(("Probability Score Distribution", fig3))

    return figures


def generate_report(df):
    report = []

    report.append("DATA CLEANING REPORT")
    report.append("=" * 40)
    report.append(f"Total Clean Records: {len(df):,}")

    report.append("\nLABEL DISTRIBUTION")
    report.append(df["label"].value_counts().to_string())

    report.append("\nGROUP DISTRIBUTION")
    report.append(df["group"].value_counts().to_string())

    report.append("\nPROBABILITY STATISTICS")
    report.append(df["p"].describe().round(4).to_string())

    report.append("\nMISSING VALUES")
    report.append(df.isnull().sum().to_string())

    return "\n".join(report)


def main():
    st.title("📊 Data Cleaning & Analysis Tool")
    st.caption(
        "Clean, validate, analyze and visualize your CSV datasets."
    )

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["Overview", "Visual Analytics", "Data Cleaning"]
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "Upload a CSV dataset to start your analysis."
    )

    uploaded_file = st.sidebar.file_uploader(
        "Upload CSV Dataset",
        type=["csv"]
    )

    if uploaded_file is None:
        st.info("Please upload a CSV dataset from the sidebar.")
        st.stop()

    try:
        df = load_dataset(uploaded_file)
        clean_df, original_rows, removed_rows = clean_dataset(df)

        if clean_df.empty:
            st.error("No valid records remain after cleaning.")
            st.stop()

        st.sidebar.success("Dataset loaded successfully!")

        total_rows = len(clean_df)
        retention = (total_rows / original_rows * 100) if original_rows else 0

        if page == "Overview":
            st.header("Dataset Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Original Records", f"{original_rows:,}")
            col2.metric("Clean Records", f"{total_rows:,}")
            col3.metric("Removed Records", f"{removed_rows:,}")
            col4.metric("Data Retention", f"{retention:.1f}%")

            st.subheader("Original Dataset Preview")
            st.dataframe(df.head(10), use_container_width=True)

            st.subheader("Cleaned Dataset Preview")
            st.dataframe(clean_df.head(10), use_container_width=True)

            st.subheader("Dataset Information")

            info_col1, info_col2 = st.columns(2)

            with info_col1:
                st.write("**Column Names**")
                st.write(clean_df.columns.tolist())

            with info_col2:
                st.write("**Data Types**")
                st.write(clean_df.dtypes.astype(str))

        elif page == "Visual Analytics":
            st.header("Visual Analytics")

            figures = create_visualizations(clean_df)

            for title, fig in figures:
                st.subheader(title)
                st.pyplot(fig, use_container_width=True)

                st.download_button(
                    f"Download {title}",
                    data=fig_to_bytes(fig),
                    file_name=title.lower().replace(" ", "_") + ".png",
                    mime="image/png",
                    key=title
                )

                plt.close(fig)

        elif page == "Data Cleaning":
            st.header("Data Cleaning Report")

            st.success("Dataset cleaning completed!")

            st.subheader("Cleaning Statistics")

            col1, col2, col3 = st.columns(3)

            col1.metric("Original Rows", f"{original_rows:,}")
            col2.metric("Cleaned Rows", f"{total_rows:,}")
            col3.metric("Removed Rows", f"{removed_rows:,}")

            st.subheader("Cleaned Dataset")
            st.dataframe(clean_df, use_container_width=True)

            st.subheader("Statistical Report")
            st.code(generate_report(clean_df))

            st.download_button(
                "Download Cleaned Dataset",
                data=clean_df.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

            st.download_button(
                "Download Cleaning Report",
                data=generate_report(clean_df),
                file_name="cleaning_report.txt",
                mime="text/plain"
            )

    except Exception as error:
        st.error(f"Error: {error}")


def fig_to_bytes(fig):
    import io

    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=DPI,
        bbox_inches="tight"
    )
    buffer.seek(0)

    return buffer.getvalue()


if __name__ == "__main__":
    main()
