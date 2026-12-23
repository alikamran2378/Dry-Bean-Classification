# Dry Bean Classification System

## Project Description
The Dry Bean Classification System is a machine learning project that predicts the variety of dry beans using their physical measurements.

The system uses K-Nearest Neighbors (KNN) for classification and K-Means for clustering. It also provides data analysis and visualizations through a simple Streamlit interface.

## Dataset
- Dataset: Dry Bean Dataset
- Original records: 13,611
- Records after removing duplicates: 13,543
- Input features: 16
- Target column: Class
- Number of bean varieties: 7

The seven bean varieties are:
- BARBUNYA
- BOMBAY
- CALI
- DERMASON
- HOROZ
- SEKER
- SIRA

## Technologies Used
- Python
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit

## Project Modules

### 1. Data Preparation (`data_module.py`)
- Loads the dataset using Pandas.
- Checks missing and duplicate values.
- Removes duplicate records.
- Prepares input features and target labels.
- Creates charts using Matplotlib.

### 2. KNN Classification (`knn_module.py`)
- Splits the dataset into 80% training and 20% testing data.
- Scales features using StandardScaler.
- Trains KNN models with K = 3, K = 5 and K = 7.
- Compares training and testing accuracy.
- Evaluates the models using accuracy and precision.
- Displays a confusion matrix.
- Predicts the variety of a new bean using 16 measurements.

### 3. K-Means Clustering (`kmeans_module.py`)
- Applies K-Means clustering.
- Creates 7 clusters.
- Groups beans based on similar measurements.
- Displays cluster counts and visualizations.

### 4. Main Interface (`app.py`)
The Streamlit application connects all three modules and provides options for dataset analysis, KNN classification and K-Means clustering.

## Model Evaluation

The KNN models are compared using three different K values.

| K Value | Training Accuracy | Testing Accuracy |
| K = 3   |      94.92%       |     91.10%       |
| K = 5   |      94.24%       |     91.55%       |
| K = 7   |      93.98%       |     91.18%       |

K = 5 achieved the highest testing accuracy of 91.55%.

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd Dry-Bean-Classification
```

### Step 3: Install Required Libraries

```bash
pip install pandas matplotlib scikit-learn streamlit
```

### Step 4: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser. If it does not open automatically, visit:

```text
http://localhost:8501
```

## Project Structure

```text
Dry-Bean-Classification/
│
├── app.py
├── data_module.py
├── knn_module.py
├── kmeans_module.py
│
├── dataset/
│   └── Dry_Bean.csv
│
├── charts/
│   ├── chart1_class_distribution.png
│   ├── chart2_area_by_class.png
│   ├── chart3_major_vs_minor_axis.png
│   ├── chart4_feature_correlation.png
│   ├── chart5_knn_confusion_matrix.png
│   └── chart6_kmeans_cluster_counts.png
│
└── README.md
```

## Conclusion

This project demonstrates how machine learning can be used to classify and group dry beans based on their physical measurements. KNN predicts the bean variety, while K-Means groups similar beans. The Streamlit interface makes the system easy to use and understand.

## Group Members
1. [Ali Kamran]
2. [Haris Irfan]
3. [Faisal Aijaz]
