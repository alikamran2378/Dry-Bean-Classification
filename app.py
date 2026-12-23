"""
Run with:
    py -m streamlit run app.py
"""

import contextlib
import io
import os

import streamlit as st
import pandas as pd

import data_module
import knn_module
import kmeans_module


st.set_page_config(page_title="Dry Bean Classification System", layout="wide")
st.title("Dry Bean Classification System")
st.write("Classify dry bean varieties with KNN and group similar beans with K-Means.")

menu = st.sidebar.selectbox(
    "Select Module",
    [
        "Dataset Information and Charts",
        "KNN Classification",
        "K-Means Clustering",
    ],
)

if menu == "Dataset Information and Charts":
    st.header("Dataset Information and Charts")

    df = data_module.load_data()
    st.subheader("Dataset Overview")
    st.write("Original dataset shape:", df.shape)
    st.write("Missing values:", int(df.isnull().sum().sum()))
    st.write("Duplicate rows:", int(df.duplicated().sum()))

    clean_df = data_module.clean_data(df, verbose=False)
    X, y = data_module.split_features_target(clean_df)

    st.write("Rows after cleaning:", len(clean_df))
    st.write("Input features:", len(X.columns))
    st.write("Target column:", data_module.TARGET_COLUMN)

    with st.expander("Show dataset columns and data types"):
        st.dataframe(pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
        }), use_container_width=True)

    with st.expander("Show number of beans in each class"):
        st.dataframe(clean_df[data_module.TARGET_COLUMN].value_counts().rename_axis("Class").reset_index(name="Records"),
                     use_container_width=True)

    st.subheader("Charts")
    data_module.create_charts(clean_df)
    chart_files = [
        ("Number of Beans in Each Class", "chart1_class_distribution.png"),
        ("Bean Area for Each Class", "chart2_area_by_class.png"),
        ("Major Axis vs Minor Axis", "chart3_major_vs_minor_axis.png"),
        ("Correlation Between Features", "chart4_feature_correlation.png"),
    ]
    for caption, filename in chart_files:
        chart_path = os.path.join(data_module.CHARTS_DIR, filename)
        st.image(chart_path, caption=caption, use_container_width=True)

elif menu == "KNN Classification":
    st.header("KNN Classification")
    df = data_module.get_clean_data()

    (X_train, X_test, X_train_scaled, X_test_scaled,
     y_train, y_test, scaler) = knn_module.prepare_data(df)

    results, best_k = knn_module.compare_k_values(
        X_train_scaled, X_test_scaled, y_train, y_test
    )

    comparison = pd.DataFrame([
        {
            "K": k,
            "Accuracy (%)": round(results[k]["accuracy"] * 100, 2),
            "Precision (%)": round(results[k]["precision"] * 100, 2),
        }
        for k in knn_module.K_VALUES
    ])
    st.subheader("Compare K Values")
    st.dataframe(comparison, use_container_width=True)
    st.success(f"Best K value: {best_k}")

    st.subheader(f"Confusion Matrix (K = {best_k})")
    labels = sorted(y_test.unique())
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test, results[best_k]["y_pred"], labels=labels)
    st.dataframe(pd.DataFrame(cm, index=labels, columns=labels), use_container_width=True)

    st.subheader("Predict a Bean")
    st.write("Enter the 16 numerical measurements to predict the bean variety.")
    sample_values = []
    columns = st.columns(2)
    for i, feature in enumerate(knn_module.FEATURE_COLUMNS):
        low = float(X_train[feature].min())
        high = float(X_train[feature].max())
        value = columns[i % 2].number_input(
            feature,
            min_value=0.0,
            value=float(X_train[feature].median()),
            format="%.6f",
            key=f"bean_{feature}",
        )
        sample_values.append(value)

    if st.button("Predict Bean Variety"):
        prediction = knn_module.predict_one_bean(
            results[best_k]["model"], scaler, sample_values
        )
        st.success(f"Predicted bean variety: {prediction}")

elif menu == "K-Means Clustering":
    st.header("K-Means Clustering")
    st.write("K-Means groups similar beans. Cluster numbers are group IDs, not bean variety predictions.")

    if st.button("Run K-Means Clustering"):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = kmeans_module.run_kmeans_module()
        st.text(output.getvalue())

        counts = result["Cluster"].value_counts().sort_index()
        st.subheader("Number of Beans in Each Cluster")
        st.bar_chart(counts)
