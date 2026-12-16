import io
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

COLUMNS = ["group", "label", "p"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(BASE_DIR, "T1_clean_cleanmodel_seed13_scores.csv")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")
CLEAN_FILE = os.path.join(BASE_DIR, "cleaned_dataset.csv")

st.set_page_config(page_title="Data Cleaning & Analysis", page_icon="📊", layout="wide")


def clean_dataset(df, remove_duplicates=False):
    df = df.copy()
    original = len(df)
    df.columns = df.columns.str.strip().str.lower()
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["group"] = df["group"].astype("string").str.strip().replace("", pd.NA)
    df[["label", "p"]] = df[["label", "p"]].apply(pd.to_numeric, errors="coerce")

    # Each row is counted once, under the first check it fails
    reasons = {}
    checks = [
        ("Missing or non-numeric values", lambda d: d[COLUMNS].notna().all(axis=1)),
        ("Invalid labels", lambda d: d["label"].isin([0, 1])),
        ("Out-of-range scores", lambda d: d["p"].between(0, 1)),
    ]
    for name, check in checks:
        before = len(df)
        df = df[check(df)]
        reasons[name] = before - len(df)

    df = df.astype({"label": int})
    duplicates = int(df.duplicated().sum())
    if remove_duplicates:
        df = df.drop_duplicates()
    reasons["Duplicates removed"] = duplicates if remove_duplicates else 0
    df = df.reset_index(drop=True)
    return df, original, original - len(df), reasons, duplicates


def create_visualizations(df):
    sns.set_theme(style="whitegrid")
    figures = []

    def new_plot(title, xlabel, ylabel):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title(title, fontsize=16, fontweight="bold")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        figures.append((title, fig))
        return ax

    for col, palette in [("label", "viridis"), ("group", "mako")]:
        name = col.title()
        ax = new_plot(f"{name} Distribution", name, "Number of Records")
        order = df[col].value_counts().index if col == "group" else None
        sns.countplot(data=df, x=col, hue=col, order=order,
                      palette=palette, legend=False, ax=ax)
        for bars in ax.containers:
            ax.bar_label(bars, padding=3)
        if col == "group":
            ax.tick_params(axis="x", rotation=20)

    ax = new_plot("Probability Score Distribution", "Probability Score", "Frequency")
    sns.histplot(data=df, x="p", hue="label", bins=30, kde=True,
                 palette="viridis", element="step", ax=ax)

    for _, fig in figures:
        fig.tight_layout()
    return figures


def save_outputs(df):
    """Save the cleaned CSV and the PNG graphs; return the PNG bytes."""
    os.makedirs(GRAPH_DIR, exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False)
    images = {}
    for title, fig in create_visualizations(df):
        name = title.lower().replace(" ", "_") + ".png"
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        images[title] = (name, buffer.getvalue())
        with open(os.path.join(GRAPH_DIR, name), "wb") as file:
            file.write(buffer.getvalue())
    return images


def generate_report(df, reasons, duplicates):
    lines = ["DATA CLEANING REPORT", "=" * 40, f"Total Clean Records: {len(df):,}",
             "\nROWS REMOVED BY REASON",
             *[f"{k}: {v:,}" for k, v in reasons.items()],
             f"Duplicate rows found: {duplicates:,}"]
    sections = {
        "LABEL DISTRIBUTION": df["label"].value_counts(),
        "GROUP DISTRIBUTION": df["group"].value_counts(),
        "PROBABILITY STATISTICS": df["p"].describe().round(4),
        "MISSING VALUES": df.isnull().sum(),
    }
    for title, data in sections.items():
        lines += [f"\n{title}", data.to_string()]
    return "\n".join(lines)


def show_metrics(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def plot(fig):
    st.plotly_chart(fig, width="stretch")


def show_dashboard(df):
    def correct(threshold):
        return (df["p"] > threshold).astype(int) == df["label"]

    show_metrics([("Records", f"{len(df):,}"),
                  ("Accuracy at 0.5", f"{correct(0.5).mean():.1%}"),
                  ("Average score", f"{df['p'].mean():.2f}")])

    st.subheader("How results change with the threshold")
    st.caption("Press play. A score above the threshold counts as label 1.")
    rows = []
    for t in [i / 10 for i in range(1, 10)]:
        hit = correct(t)
        for label in [0, 1]:
            part = hit[df["label"] == label]
            for result, mask in [("Correct", part), ("Wrong", ~part)]:
                rows.append({"Threshold": t, "Label": f"Label {label}",
                             "Result": result, "Records": int(mask.sum())})
    steps = pd.DataFrame(rows)
    plot(px.bar(steps, x="Label", y="Records", color="Result", barmode="group",
                animation_frame="Threshold", text="Records",
                color_discrete_map={"Correct": "#1b9e77", "Wrong": "#d95f02"},
                range_y=[0, steps["Records"].max() * 1.1]))

    st.subheader("Accuracy as the threshold rises")
    accuracy = [correct(t / 20).mean() * 100 for t in range(1, 20)]
    trail = pd.DataFrame(
        [{"Frame": i, "Threshold": (j + 1) / 20, "Accuracy (%)": accuracy[j]}
         for i in range(19) for j in range(i + 1)])
    plot(px.line(trail, x="Threshold", y="Accuracy (%)", animation_frame="Frame",
                 markers=True, range_x=[0, 1],
                 range_y=[min(accuracy) - 2, max(accuracy) + 2]))

    st.subheader("Score spread building up")
    shuffled = df.sample(frac=1, random_state=42)
    frames = pd.concat([shuffled.head(len(df) * i // 10).assign(Loaded=f"{i * 10}%")
                        for i in range(1, 11)])
    top = pd.cut(df["p"], [i / 20 for i in range(21)],
                 include_lowest=True).value_counts().max()
    spread = px.histogram(frames, x="p", color="group", animation_frame="Loaded",
                          range_x=[0, 1], range_y=[0, top * 1.1])
    bins = dict(start=0, end=1, size=0.05)
    spread.update_traces(xbins=bins)
    for frame in spread.frames:
        for trace in frame.data:
            trace.xbins = bins
    plot(spread)

    st.subheader("Records by source")
    plot(px.pie(df, names="group", hole=0.6))


def add_rotation(fig):
    def eye(step):
        angle = math.radians(step * 5)
        return dict(x=1.9 * math.cos(angle), y=1.9 * math.sin(angle), z=0.9)

    fig.frames = [go.Frame(layout=dict(scene_camera_eye=eye(s))) for s in range(73)]
    play = dict(label="▶ Rotate", method="animate",
                args=[None, dict(frame=dict(duration=80, redraw=True),
                                 transition=dict(duration=0))])
    fig.update_layout(height=550, scene_camera_eye=eye(0),
                      updatemenus=[dict(type="buttons", buttons=[play])])
    return fig


def bars_3d(counts):
    fig = go.Figure([
        go.Scatter3d(x=[str(name)] * 2, y=[0, 0], z=[0, int(v)], mode="lines+text",
                     line=dict(width=40), text=["", f"{v:,}"],
                     textposition="top center", name=str(name))
        for name, v in counts.items()])
    fig.update_layout(scene=dict(
        xaxis_title="", yaxis=dict(visible=False),
        zaxis=dict(title="Records", range=[0, counts.max() * 1.15])))
    return add_rotation(fig)


def show_visuals(df, images):
    st.header("Visual Analytics")
    for col in ["label", "group"]:
        st.subheader(f"{col.title()} Distribution")
        plot(bars_3d(df[col].value_counts()))

    st.subheader("Probability Score Distribution")
    sample = df.sample(min(len(df), 2000), random_state=42).reset_index()
    fig = px.scatter_3d(sample, x="p", y="group", z="index", color="label",
                        opacity=0.6, labels={"index": "Row number"})
    fig.update_traces(marker_size=3)
    plot(add_rotation(fig))

    st.subheader("Download 2D charts")
    for title, (name, data) in images.items():
        st.download_button(f"Download {title}", data, name, "image/png", key=title)


def show_overview(raw, df, original, removed):
    st.header("Dataset Overview")
    show_metrics([("Original Records", f"{original:,}"),
                  ("Clean Records", f"{len(df):,}"),
                  ("Removed Records", f"{removed:,}"),
                  ("Data Retention", f"{len(df) / original:.1%}")])
    for title, data in [("Original", raw), ("Cleaned", df)]:
        st.subheader(f"{title} Dataset Preview")
        st.dataframe(data.head(10), width="stretch")
    st.subheader("Dataset Information")
    left, right = st.columns(2)
    left.write("**Column Names**")
    left.write(df.columns.tolist())
    right.write("**Data Types**")
    right.write(df.dtypes.astype(str))


def show_cleaning(df, original, removed, reasons, duplicates):
    st.header("Data Cleaning Report")
    st.success("Dataset cleaning completed!")
    st.subheader("Cleaning Statistics")
    show_metrics([("Original Rows", f"{original:,}"),
                  ("Cleaned Rows", f"{len(df):,}"),
                  ("Removed Rows", f"{removed:,}")])
    st.subheader("Rows Removed by Reason")
    st.table(pd.Series(reasons, name="Rows"))
    st.caption(f"Duplicate rows found: {duplicates:,}")
    st.subheader("Cleaned Dataset")
    st.dataframe(df, width="stretch")
    st.subheader("Statistical Report")
    report = generate_report(df, reasons, duplicates)
    st.code(report)
    st.download_button("Download Cleaned Dataset", df.to_csv(index=False).encode(),
                       "cleaned_dataset.csv", "text/csv")
    st.download_button("Download Cleaning Report", report,
                       "cleaning_report.txt", "text/plain")


def main():
    st.markdown(
        '<div style="background:linear-gradient(120deg,#12343b,#1b9e77);'
        'padding:1.4rem 1.6rem;border-radius:12px;color:#fff;margin-bottom:1rem">'
        '<div style="font-size:1.8rem;font-weight:700">Prediction Score Dashboard</div>'
        '<div>Clean, check and explore binary-label model scores</div></div>',
        unsafe_allow_html=True)

    st.sidebar.title("📊 Score Analyzer")
    page = st.sidebar.radio(
        "Pages", ["Dashboard", "Overview", "Visual Analytics", "Data Cleaning"],
        label_visibility="collapsed")
    st.sidebar.markdown("---")
    upload = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])
    dedupe = st.sidebar.checkbox(
        "Remove duplicate rows", value=False,
        help="Use only if identical rows are truly repeated records.")
    if upload is None:
        st.sidebar.caption("Showing sample data. Upload a CSV to replace it.")

    try:
        raw = pd.read_csv(upload if upload is not None else SAMPLE)
        df, original, removed, reasons, duplicates = clean_dataset(raw, dedupe)
        if df.empty:
            st.error("No valid records remain after cleaning.")
            st.stop()

        # Save again only when the cleaned data changes
        key = int(pd.util.hash_pandas_object(df).sum())
        if st.session_state.get("key") != key or not os.path.exists(CLEAN_FILE):
            st.session_state["images"] = save_outputs(df)
            st.session_state["key"] = key

        if page == "Dashboard":
            show_dashboard(df)
        elif page == "Overview":
            show_overview(raw, df, original, removed)
        elif page == "Visual Analytics":
            show_visuals(df, st.session_state["images"])
        else:
            show_cleaning(df, original, removed, reasons, duplicates)
    except Exception as error:
        st.error(f"Error: {error}")


if __name__ == "__main__":
    main()