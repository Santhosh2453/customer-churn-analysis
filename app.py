import pandas as pd                     # dataframes & CSV reading
import numpy as np                      # numerical operations
import matplotlib.pyplot as plt         # plotting (visualizations)
import seaborn as sns                   # nicer plots 


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score
                             , classification_report,
                             mean_squared_error, r2_score,
                             silhouette_score)


df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df['gender']=df['gender'].replace({'Male' : 0, 'Female' :1 })
df['Churn']=df['Churn'].replace({'Yes' : 0, 'No' :1 })
df = df.drop('customerID', axis=1)
print("The first 5 values :", df.head())
print("DataFrame Info:",df.info())
print("Statistical Summary (numerical columns)/n",df.describe())
print(" Shape of the DataFrame (rows, columns):/n",df.shape)
print("Column Names in the DataFrame:",df.columns.tolist())

#Handle Missing or Invalid Data
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')  #nan

print("Missing values in each column:",df.isnull().sum())

df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Split features and target
X = df.drop('Churn', axis=1)
y = df['Churn']

print("Features shape:   ", X.shape)
print("Target shape:     ", y.shape)


# Handle Remaining Categorical Columns (Or) Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(exclude=['object']).columns

print("Categorical columns:", categorical_cols.tolist())
print("Numerical columns:", numerical_cols.tolist())


# Define transformations or encoding + scaling together
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine into one ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

#Train/Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training set size:", X_train.shape)
print("Test set size:", X_test.shape)




#-----------Algoritham -------------------------------------


# --- Classification: RandomForest ---
clf_pipeline = Pipeline([
    ('preprocessor', preprocessor),               # Preprocess numeric & categorical features
    ('classifier', RandomForestClassifier(random_state=42))
])
clf_pipeline.fit(X_train, y_train)               # Train model
y_pred = clf_pipeline.predict(X_test)           # Predict on test set
print("----- Classification Metrics -----")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# --- Regression: GradientBoosting (Predict TotalCharges) ---
numerical_cols_reg = [col for col in numerical_cols if col != 'TotalCharges']  # exclude target
preprocessor_reg = ColumnTransformer([
    ('num', numeric_transformer, numerical_cols_reg),
    ('cat', categorical_transformer, categorical_cols)
])

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    df.drop('TotalCharges', axis=1), df['TotalCharges'], test_size=0.2, random_state=42
)

reg_pipeline = Pipeline([
    ('preprocessor', preprocessor_reg),
    ('regressor', GradientBoostingRegressor(random_state=42))
])
reg_pipeline.fit(X_train_reg, y_train_reg)
y_pred_reg = reg_pipeline.predict(X_test_reg)
print("----- Regression Metrics -----")
print("MSE:", mean_squared_error(y_test_reg, y_pred_reg))
print("R2 Score:", r2_score(y_test_reg, y_pred_reg))


# --- Clustering: KMeans (Customer Segmentation) ---
X_cluster = preprocessor.fit_transform(X)      # Preprocess all features
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_cluster)
print("----- Clustering Metrics -----")
print("Silhouette Score:", silhouette_score(X_cluster, df['Cluster']))


# Visualizations

#  Classification: Churn distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Churn', data=df)
plt.title("Churn Distribution (0=Yes, 1=No)")
plt.show()

#  Regression: TotalCharges vs Tenure
plt.figure(figsize=(6,4))
sns.scatterplot(x='tenure', y='TotalCharges', hue='Churn', data=df, palette='Set1')
plt.title("TotalCharges vs Tenure (colored by Churn)")
plt.xlabel("Tenure (months)")
plt.ylabel("TotalCharges")
plt.show()

# Feature Importance: RandomForest
clf = clf_pipeline.named_steps['classifier']  # Extract trained classifier
# Get feature names after preprocessing
feature_names_num = numerical_cols
feature_names_cat = clf_pipeline.named_steps['preprocessor'].named_transformers_['cat'] \
                    .named_steps['onehot'].get_feature_names_out(categorical_cols)
feature_names = list(feature_names_num) + list(feature_names_cat)
importances = clf.feature_importances_
feat_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values(by='Importance', ascending=False).head(10)

plt.figure(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=feat_importance_df)
plt.title("Top 10 Feature Importances (RandomForest)")
plt.show()

#  Clustering: Visualize KMeans clusters using PCA (2D)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_cluster)

plt.figure(figsize=(6,5))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=df['Cluster'], palette='Set2')
plt.title("Customer Segments (KMeans, 3 clusters)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()
