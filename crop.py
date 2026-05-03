# ==========================================
# AI BASED CROP RECOMMENDATION SYSTEM (FINAL)
# ==========================================

import pandas as pd
import os
import kagglehub
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("Downloading dataset...")
path = kagglehub.dataset_download("atharvaingle/crop-recommendation-dataset")
data = pd.read_csv(os.path.join(path, "Crop_recommendation.csv"))

print("\nDataset Loaded Successfully!\n")

# ==========================================
# 2. PREPARE DATA
# ==========================================

X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================
# 3. TRAIN MODELS
# ==========================================

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)

# Predictions
rf_pred = rf_model.predict(X_test)
dt_pred = dt_model.predict(X_test)

# Feature Importance
importance = pd.Series(rf_model.feature_importances_, index=X.columns)

# ==========================================
# 4. FUNCTION: CROP PREDICTION
# ==========================================

def recommend_crop(N, P, K, temperature, humidity, ph, rainfall):
    input_data = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=X.columns
    )
    return rf_model.predict(input_data)[0]

# ==========================================
# 5. MENU SYSTEM
# ==========================================

while True:
    print("\n===================================")
    print("AI CROP RECOMMENDATION SYSTEM")
    print("===================================")
    print("1. View Dataset Info")
    print("2. Show Visualization")
    print("3. Show Model Accuracy")
    print("4. Show Confusion Matrix")
    print("5. Show Feature Importance")
    print("6. Predict Crop")
    print("7. Exit")

    choice = input("Enter your choice: ")

    # ======================================
    # OPTION 1: DATASET INFO
    # ======================================
    if choice == "1":
        print("\nDataset Info:\n")
        print(data.info())

        print("\nStatistical Summary:\n")
        print(data.describe())

        print("\nCrop Distribution:\n")
        print(data['label'].value_counts())

    # ======================================
    # OPTION 2: VISUALIZATION (FIXED)
    # ======================================
    elif choice == "2":
        plt.figure(figsize=(10,5))
        sns.countplot(x='label', data=data)
        plt.xticks(rotation=90)
        plt.title("Crop Distribution")

        # Non-blocking visualization
        plt.show(block=False)
        plt.pause(3)   # show for 3 seconds
        plt.close()

    # ======================================
    # OPTION 3: ACCURACY
    # ======================================
    elif choice == "3":
        print("\nModel Accuracy:")
        print("Random Forest:", round(accuracy_score(y_test, rf_pred)*100, 2), "%")
        print("Decision Tree:", round(accuracy_score(y_test, dt_pred)*100, 2), "%")

    # ======================================
    # OPTION 4: CONFUSION MATRIX
    # ======================================
    elif choice == "4":
        print("\nConfusion Matrix (Random Forest):\n")
        print(confusion_matrix(y_test, rf_pred))

    # ======================================
    # OPTION 5: FEATURE IMPORTANCE
    # ======================================
    elif choice == "5":
        print("\nFeature Importance:\n")
        print(importance.sort_values(ascending=False))

    # ======================================
    # OPTION 6: PREDICT CROP
    # ======================================
    elif choice == "6":
        try:
            print("\nEnter Soil & Weather Details:\n")

            N = float(input("Nitrogen: "))
            P = float(input("Phosphorus: "))
            K = float(input("Potassium: "))
            temp = float(input("Temperature (°C): "))
            humidity = float(input("Humidity (%): "))
            ph = float(input("pH value: "))
            rainfall = float(input("Rainfall (mm): "))

            result = recommend_crop(N, P, K, temp, humidity, ph, rainfall)

            print("\nRecommended Crop:", result)

        except:
            print("\nInvalid input! Please enter numeric values.")

    # ======================================
    # OPTION 7: EXIT
    # ======================================
    elif choice == "7":
        print("\nExiting system. Thank you!")
        break

    else:
        print("\nInvalid choice! Please try again.")
