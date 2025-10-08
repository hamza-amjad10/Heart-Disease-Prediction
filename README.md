# 🩺 Framingham CHD Predictor

A **machine learning project** that predicts the **10-year risk of Coronary Heart Disease (CHD)** using the **Framingham Heart Study** dataset.
Multiple models were compared, and **Logistic Regression** was selected due to its balanced performance across both classes and strong interpretability.

---

## 📘 Overview

The aim of this project is to identify individuals at risk of CHD based on health and lifestyle factors such as cholesterol, BMI, blood pressure, smoking, and glucose.
The workflow includes:

* Data preprocessing using **`ColumnTransformer`**
* Missing value handling with **mean/median imputation**
* Feature scaling via **StandardScaler**
* **SMOTE** oversampling for class imbalance
* Model evaluation using multiple classifiers

---

## ⚙️ Technologies Used

* **Python**, **pandas**, **NumPy**, **scikit-learn**, **imblearn**
* **Matplotlib**, **Seaborn** (visualization)
* **XGBoost**, **Joblib** (model persistence)
* **Streamlit** (interactive web deployment)

---

## 🧠 Models Evaluated

| Model                    | Accuracy | Key Observations                                       |
| ------------------------ | -------- | ------------------------------------------------------ |
| **Logistic Regression**  | 0.67     | Balanced results for both classes, interpretable model |
| **Decision Tree**        | 0.70     | Slightly higher recall but less consistent             |
| **Random Forest**        | 0.77     | More stable but slightly biased toward majority class  |
| **K-Nearest Neighbors**  | 0.60     | Low accuracy, struggled with imbalance                 |
| **Gaussian Naive Bayes** | 0.82     | Highest accuracy but uneven class handling             |
| **XGBoost**              | 0.78     | Strong performance but lower interpretability          |

**Chosen Model:** `Logistic Regression` — although accuracy (0.67) is lower, it provides **more balanced recall and precision** between classes, making it reliable for healthcare prediction tasks.

---

## 📊 Model Evaluation (Logistic Regression)

```
Confusion Matrix:
[[507 218]
 [ 63  60]]

Classification Report:
Precision (0): 0.89 | Recall (0): 0.70  
Precision (1): 0.22 | Recall (1): 0.49  
Accuracy: 0.668
```

* Achieved balanced recognition for both healthy and at-risk groups.
* Performs consistently with oversampled data using SMOTE.

---

## 🧩 Pipeline Summary

* Full ML pipeline created using **Imbalanced-Learn**.
* Includes preprocessing, scaling, imputation, and resampling in one workflow.
* Model stored via `joblib.dump()` and loaded by the Streamlit app for predictions.

---

## 🌐 Streamlit Web App

The trained Logistic Regression model is integrated into a **Streamlit web interface**, allowing users to input personal health parameters and get instant CHD risk predictions.

* ✅ Positive predictions display a health advisory message.
* 💖 Negative predictions trigger a celebratory “low-risk” message.

---

## 🚀 How to Run Locally

1. Clone this repository:

   
   git clone https://github.com/yourusername/framingham-chd-predictor.git
  

2. Run the app:

   
   streamlit run app.py
   

---

## 🏁 Conclusion

Although Logistic Regression achieved a lower accuracy as compared to other models like random forest etc., it performed significantly better on the minority class, showing stronger recall and precision for detecting positive (at-risk) cases.
This balance between classes makes it more suitable for real-world healthcare applications, where identifying true risk cases is more critical than maximizing accuracy alone.
The dataset still has room for improvement with further data cleaning, feature engineering, and class distribution tuning, both precision and recall can be improved even further to enhance the model’s predictive reliability.
