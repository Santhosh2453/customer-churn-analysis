# 📊 Customer Churn Analysis – Telco Dataset

## 🧠 Project Overview
This project focuses on analyzing and predicting customer churn using a real-world Telco dataset.  
It demonstrates the use of **data preprocessing**, **machine learning models**, and **data visualization** to gain insights into customer behavior and business retention strategies.

The project includes:
- **Classification**: Predict whether a customer will churn or not  
- **Regression**: Predict the total charges of a customer  
- **Clustering**: Segment customers based on their characteristics

---

## 🛠️ Technologies & Libraries Used
- **Python**
- **Pandas**, **NumPy** – Data manipulation and analysis  
- **Matplotlib**, **Seaborn** – Data visualization  
- **Scikit-learn** – Machine learning (classification, regression, clustering)  

---

## 📂 Dataset
**File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`  
The dataset contains demographic, account, and service details for telecom customers, including whether they have churned.

### Key Columns:
- `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- `tenure`, `MonthlyCharges`, `TotalCharges`
- `Contract`, `PaymentMethod`, `InternetService`
- `Churn` (Target variable)

---

## ⚙️ Project Workflow

### 1️⃣ Data Preprocessing
- Removed unnecessary columns (e.g., `customerID`)
- Converted categorical values (`gender`, `Churn`) into numeric format
- Handled missing values in `TotalCharges`
- Identified categorical and numerical columns for separate preprocessing
- Built a **ColumnTransformer** with **Pipelines** for encoding, imputing, and scaling data

### 2️⃣ Machine Learning Models
#### 🔹 Classification – Random Forest
- Model: `RandomForestClassifier`
- Goal: Predict customer churn (`Churn`)
- Metrics: Accuracy, Classification Report

#### 🔹 Regression – Gradient Boosting
- Model: `GradientBoostingRegressor`
- Goal: Predict `TotalCharges`
- Metrics: Mean Squared Error (MSE), R² Score

#### 🔹 Clustering – KMeans
- Model: `KMeans`
- Goal: Segment customers into groups
- Metrics: Silhouette Score
- Visualization via PCA (2D plot)

---

## 📊 Visualizations
- **Churn Distribution:** Bar plot of churn vs non-churn customers  
- **Regression:** Relationship between `tenure` and `TotalCharges`  
- **Feature Importance:** Top 10 important features influencing churn  
- **Customer Segmentation:** K-Means clusters visualized using PCA  

---

## 🧪 Results (Example)
| Task | Model | Metric | Score |
|------|--------|---------|-------|
| Classification | RandomForestClassifier | Accuracy | ~0.79 |
| Regression | GradientBoostingRegressor | R² Score | ~0.84 |
| Clustering | KMeans (3 clusters) | Silhouette | ~0.52 |

*(Your exact values may vary slightly depending on runtime.)*

---

## 🚀 How to Run the Project

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/customer-churn-analysis.git
cd customer-churn-analysis
pip install -r requirements.txt
python app.py
