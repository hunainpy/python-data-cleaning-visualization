# Data Cleaning & Analysis Tool for Prediction Scores

A Streamlit app that validates, cleans and visualizes CSV files of binary-label prediction scores.

## Input format

Upload a CSV with these columns (other columns are kept):

| Column | Meaning | Valid values |
|---|---|---|
| `group` | Category or source of the record | Non-empty text |
| `label` | Class label | `0` or `1` |
| `p` | Probability score | Number from 0 to 1 |

Column names are not case-sensitive, and surrounding spaces are ignored.

## Cleaning steps

1. Standardizes column names and checks that the required columns exist.
2. Trims spaces in `group` and treats empty text as missing.
3. Converts `label` and `p` to numbers.
4. Removes rows with missing or non-numeric required values.
5. Removes rows with a label other than 0 or 1, or a score outside 0 to 1.
6. Counts duplicate rows, and removes them only if you tick **Remove duplicate rows**.

The report shows how many rows were removed for each reason. A row is counted under the first check it fails.

**Note on duplicates:** without a unique ID or source text, two different records with the same values look like duplicates, so they are kept by default.

## Findings from the sample data

Based on all 5,547 rows of the sample file, assuming `p` is the predicted probability of label 1 and using a 0.5 threshold:

- **Accuracy is 91.0%.** The model correctly scores 95.3% of label 0 rows and 88.6% of label 1 rows, so it misses label 1 more often.
- **Label and source are fully overlapped.** All label 0 rows are `financial_headline` and all label 1 rows are `gnews_crypto_headline`. The model may be recognizing the source or topic instead of what the label is meant to measure.
- **Recommendation:** before relying on the model, test it on data where each source contains both labels.

## App pages

- **Dashboard:** key numbers, an animated threshold chart, score spread and records by source. It opens with the sample data.

- **Overview:** original, clean and removed row counts, data retention, previews, column names and data types.
- **Visual Analytics:** label distribution, group distribution and score distribution by label, each downloadable as a PNG.
- **Data Cleaning:** the cleaned data and a summary report, with CSV and TXT downloads.

## Technologies

Python, Streamlit, Pandas, Plotly, Matplotlib, Seaborn

## Installation

```bash
git clone https://github.com/hunainpy/python-data-cleaning-visualization.git
cd python-data-cleaning-visualization
pip install -r requirements.txt
```

## Usage

```bash
streamlit run main.py
```

Open the local address shown in the terminal (usually http://localhost:8501) and upload a CSV from the sidebar. `T1_clean_cleanmodel_seed13_scores.csv` is included as a sample.

## Author

**Syed Hunain**

- GitHub: https://github.com/hunainpy
- LinkedIn: https://linkedin.com/in/syed-hunain1