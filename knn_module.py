import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

import data_module
from data_module import FEATURE_COLUMNS, CHARTS_DIR

K_VALUES = [3, 5, 7]


# Data ko features aur target mein divide karke 80% training aur 20% testing mein split karna aur phir scale karna
def prepare_data(df):

    X, y = data_module.split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n--- TRAIN / TEST SPLIT (80% / 20%, stratified) ---")
    print("Training rows:", len(X_train))
    print("Testing rows :", len(X_test))
    print("Features scaled with StandardScaler (fitted on training data only).")

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler


# K ki 3 different values par KNN models train karna aur unki accuracy aur precision compare karna
def compare_k_values(X_train_scaled, X_test_scaled, y_train, y_test):

    print("\n--- KNN COMPARISON (K = 3, 5, 7) ---")
    print(f"{'K':<5}{'Accuracy %':>14}{'Precision %':>16}")

    results = {}
    for k in K_VALUES:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)

        results[k] = {"model": model, "y_pred": y_pred, "accuracy": accuracy, "precision": precision}
        print(f"{k:<5}{accuracy * 100:>13.2f}%{precision * 100:>15.2f}%")

    best_k = max(K_VALUES, key=lambda k: results[k]["accuracy"])
    print(f"\nBest K = {best_k}  (highest accuracy on the test set)")

    return results, best_k


# Best KNN model ki confusion matrix calculate karna, display karna aur chart save karna
def show_confusion_matrix(y_test, y_pred, k):

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print(f"\n--- CONFUSION MATRIX for K = {k} ---")
    print("(rows = actual class, columns = predicted class)")
    table = pd.DataFrame(cm, index=labels, columns=labels)
    print(table.to_string())

    os.makedirs(CHARTS_DIR, exist_ok=True)
    plt.figure(figsize=(8, 6.5))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar(label="Number of beans")
    plt.xticks(range(len(labels)), labels, rotation=45)
    plt.yticks(range(len(labels)), labels)

    for i in range(len(labels)):
        for j in range(len(labels)):
            colour = "white" if cm[i, j] > cm.max() / 2 else "black"
            plt.text(j, i, cm[i, j], ha="center", va="center", color=colour)

    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title(f"KNN Confusion Matrix (K = {k})")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "chart5_knn_confusion_matrix.png"), dpi=120)
    plt.close()

    print("Chart saved: charts/chart5_knn_confusion_matrix.png")


# Naye bean ki 16 measurements ko scale karke trained model se uski variety predict karna
def predict_one_bean(model, scaler, bean_values):

    bean = pd.DataFrame([bean_values], columns=FEATURE_COLUMNS)
    bean_scaled = scaler.transform(bean)

    return model.predict(bean_scaled)[0]


# User se bean ki 16 measurements input lena aur training data ki minimum aur maximum range batana
def ask_for_bean(X_train):

    print("\nEnter the 16 measurements of the bean.")
    print("(The range seen in the dataset is shown in brackets.)")

    values = []
    for col in FEATURE_COLUMNS:
        low, high = X_train[col].min(), X_train[col].max()

        while True:
            text = input(f"  {col} [{low:.4f} to {high:.4f}]: ").strip()

            try:
                value = float(text)
                break
            except ValueError:
                print("  Please type a number.")

        if value < low or value > high:
            print("  Note: this value is outside the range seen in the dataset.")

        values.append(value)

    return values


# User ko new bean predict karne ke 2 options dena ya prediction menu se wapas jana
def prediction_menu(model, scaler, X_train, X_test, y_test, k):

    while True:
        print(f"\n--- PREDICT A NEW BEAN (using K = {k}) ---")
        print("1. Type my own 16 measurements")
        print("2. Use a sample bean from the test data")
        print("3. Back to main menu")

        choice = input("Choose (1-3): ").strip()

        if choice == "1":
            values = ask_for_bean(X_train)
            print("\nPredicted bean variety:", predict_one_bean(model, scaler, values))

        elif choice == "2":
            values = X_test.iloc[0].tolist()

            print("\nSample bean measurements:")
            for name, value in zip(FEATURE_COLUMNS, values):
                print(f"  {name:<18}{value:.6f}")

            print("\nActual variety   :", y_test.iloc[0])
            print("Predicted variety:", predict_one_bean(model, scaler, values))

        elif choice == "3":
            break

        else:
            print("Invalid choice. Please type 1, 2 or 3.")


# Pura KNN module execute karna: data prepare karna, models compare karna, confusion matrix dikhana aur prediction menu chalana
def run_knn_module(df=None):

    if df is None:
        df = data_module.get_clean_data()

    (X_train, X_test, X_train_scaled, X_test_scaled,
     y_train, y_test, scaler) = prepare_data(df)

    results, best_k = compare_k_values(X_train_scaled, X_test_scaled, y_train, y_test)

    show_confusion_matrix(y_test, results[best_k]["y_pred"], best_k)

    prediction_menu(results[best_k]["model"], scaler, X_train, X_test, y_test, best_k)


if __name__ == "__main__":
    run_knn_module()
