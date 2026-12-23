"""
data_module.py  (Student A)
---------------------------
Job of this module:
  1. Load the dataset
  2. Show basic information (shape, columns, data types, missing values, duplicates)
  3. Check the 16 features and clean the data
  4. Separate input features (X) and target (y)
  5. Create 4 charts with Matplotlib and save them in the charts/ folder
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # save charts as image files (no pop-up windows)
import matplotlib.pyplot as plt

# ---------- Settings used by the whole project ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "Dry_Bean.csv")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")

TARGET_COLUMN = "Class"

# The same 16 features are used everywhere (KNN and K-Means).
# Note: the spelling "AspectRation" is the original spelling in the CSV file.
FEATURE_COLUMNS = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
]


# ---------- Step 1: load ----------
def load_data(path=DATASET_PATH):
    """Read the CSV file into a Pandas DataFrame."""
    return pd.read_csv(path)


# ---------- Step 2: basic information ----------
def show_basic_info(df):
    """Print shape, columns, data types, missing values and duplicates."""
    print("\n--- BASIC DATASET INFORMATION ---")
    print("Shape (rows, columns):", df.shape)
    print("\nColumn names:")
    print(list(df.columns))
    print("\nData types:")
    print(df.dtypes.to_string())
    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())
    print("\nTotal missing values:", df.isnull().sum().sum())
    print("Duplicate rows      :", df.duplicated().sum())
    print("\nNumber of beans in each class:")
    print(df[TARGET_COLUMN].value_counts().to_string())


# ---------- Step 3: inspect the features ----------
def check_features(df):
    """Inspect each of the 16 features. A feature would be removed only if
    it is constant (same value everywhere) or invalid (missing / zero / negative)."""
    print("\n--- FEATURE CHECK (all 16 measurements) ---")
    print(f"{'Feature':<18}{'Min':>12}{'Max':>12}{'Unique':>9}   Status")
    removed = []
    for col in FEATURE_COLUMNS:
        smallest = df[col].min()
        largest = df[col].max()
        unique_values = df[col].nunique()
        if unique_values == 1:
            status = "REMOVE (constant)"
            removed.append(col)
        elif df[col].isnull().any() or smallest <= 0:
            status = "REMOVE (invalid)"
            removed.append(col)
        else:
            status = "OK - keep"
        print(f"{col:<18}{smallest:>12.4f}{largest:>12.4f}{unique_values:>9}   {status}")
    if not removed:
        print("\nResult: no feature is constant or invalid, so all 16 features are kept.")
    return removed


# ---------- Step 4: clean ----------
def clean_data(df, verbose=True):
    """Remove duplicate rows and handle missing values (if any)."""
    rows_before = len(df)

    df = df.drop_duplicates()                 # remove repeated rows
    duplicates_removed = rows_before - len(df)

    missing_total = df.isnull().sum().sum()
    if missing_total > 0:
        df = df.dropna()                      # drop rows that have missing values

    df = df.reset_index(drop=True)

    if verbose:
        print("\n--- DATA CLEANING ---")
        print("Rows before cleaning :", rows_before)
        print("Duplicate rows removed:", duplicates_removed)
        print("Missing values found  :", missing_total,
              "(nothing to fix)" if missing_total == 0 else "(rows dropped)")
        print("Rows after cleaning   :", len(df))
    return df


# ---------- Step 5: separate X and y ----------
def split_features_target(df):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return X, y


# ---------- Step 6: charts ----------
def create_charts(df):
    """Create 4 charts and save them in the charts/ folder."""
    os.makedirs(CHARTS_DIR, exist_ok=True)
    class_names = sorted(df[TARGET_COLUMN].unique())

    # Chart 1: how many beans in each class (bar chart)
    counts = df[TARGET_COLUMN].value_counts().reindex(class_names)
    plt.figure(figsize=(8, 5))
    plt.bar(counts.index, counts.values, color="steelblue")
    plt.title("Number of Beans in Each Class")
    plt.xlabel("Bean Class")
    plt.ylabel("Number of Beans")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "chart1_class_distribution.png"), dpi=120)
    plt.close()

    # Chart 2: Area of beans for each class (box plot)
    area_by_class = [df[df[TARGET_COLUMN] == c]["Area"] for c in class_names]
    plt.figure(figsize=(8, 5))
    plt.boxplot(area_by_class)
    plt.title("Bean Area for Each Class")
    plt.xlabel("Bean Class")
    plt.ylabel("Area (pixels)")
    plt.xticks(range(1, len(class_names) + 1), class_names, rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "chart2_area_by_class.png"), dpi=120)
    plt.close()

    # Chart 3: Major axis vs Minor axis, coloured by class (scatter plot)
    plt.figure(figsize=(8, 6))
    for c in class_names:
        part = df[df[TARGET_COLUMN] == c]
        plt.scatter(part["MajorAxisLength"], part["MinorAxisLength"],
                    s=6, alpha=0.5, label=c)
    plt.title("Major Axis Length vs Minor Axis Length")
    plt.xlabel("MajorAxisLength")
    plt.ylabel("MinorAxisLength")
    plt.legend(markerscale=3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "chart3_major_vs_minor_axis.png"), dpi=120)
    plt.close()

    # Chart 4: correlation between the 16 features (heatmap)
    corr = df[FEATURE_COLUMNS].corr()
    plt.figure(figsize=(9, 7.5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(FEATURE_COLUMNS)), FEATURE_COLUMNS, rotation=90)
    plt.yticks(range(len(FEATURE_COLUMNS)), FEATURE_COLUMNS)
    plt.title("Correlation Between the 16 Features")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "chart4_feature_correlation.png"), dpi=120)
    plt.close()

    print("\n--- CHARTS ---")
    print("4 charts were saved in the folder:", CHARTS_DIR)
    print("  chart1_class_distribution.png")
    print("  chart2_area_by_class.png")
    print("  chart3_major_vs_minor_axis.png")
    print("  chart4_feature_correlation.png")


# ---------- Helper used by the other modules ----------
def get_clean_data():
    """Load + clean the dataset quietly. Used by KNN and K-Means modules."""
    return clean_data(load_data(), verbose=False)


# ---------- Run the whole Student A part ----------
def run_data_module():
    """Menu option 1: dataset information and charts."""
    df = load_data()
    show_basic_info(df)
    check_features(df)
    df = clean_data(df)

    X, y = split_features_target(df)
    print("\n--- FEATURES AND TARGET ---")
    print("X (input features) shape:", X.shape, "-> 16 measurements")
    print("y (target) shape        :", y.shape, "-> the 'Class' column")

    create_charts(df)
    return df


if __name__ == "__main__":
    run_data_module()
