# ============================================================================
# COMPREHENSIVE ML PROJECTS: Property Price, Customer Churn & Disease Detection
# ============================================================================
# This notebook covers three complete ML projects with EDA, preprocessing, 
# modeling, and evaluation

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                             accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("PART A: PROPERTY PRICE PREDICTION")
print("=" * 80)

# ============================================================================
# PART A: PROPERTY PRICE PREDICTION (REGRESSION)
# ============================================================================

# Load data
property_df = pd.read_csv('/mnt/user-data/uploads/Data_file_-_data_file.csv')

print("\n1. DATA OVERVIEW")
print("-" * 80)
print(f"Dataset shape: {property_df.shape}")
print(f"\nFirst few rows:")
print(property_df.head())
print(f"\nData types:\n{property_df.dtypes}")
print(f"\nMissing values:\n{property_df.isnull().sum()}")
print(f"\nBasic statistics:\n{property_df.describe()}")

# ============================================================================
# EXPLORATORY DATA ANALYSIS - PROPERTY PRICE
# ============================================================================

print("\n2. EXPLORATORY DATA ANALYSIS")
print("-" * 80)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Property Price Prediction - EDA', fontsize=16, fontweight='bold')

# Distribution of median house value
axes[0, 0].hist(property_df['median_house_value'], bins=50, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Distribution of Median House Value')
axes[0, 0].set_xlabel('Value ($)')

# Median income vs house value
axes[0, 1].scatter(property_df['median_income'], property_df['median_house_value'], alpha=0.5)
axes[0, 1].set_title('Median Income vs House Value')
axes[0, 1].set_xlabel('Median Income')
axes[0, 1].set_ylabel('House Value ($)')

# Population distribution
axes[0, 2].hist(property_df['population'], bins=50, color='lightcoral', edgecolor='black')
axes[0, 2].set_title('Distribution of Population')
axes[0, 2].set_xlabel('Population')

# Total rooms vs house value
axes[1, 0].scatter(property_df['total_rooms'], property_df['median_house_value'], alpha=0.5)
axes[1, 0].set_title('Total Rooms vs House Value')
axes[1, 0].set_xlabel('Total Rooms')
axes[1, 0].set_ylabel('House Value ($)')

# Housing age distribution
axes[1, 1].hist(property_df['housing_median_age'], bins=50, color='lightgreen', edgecolor='black')
axes[1, 1].set_title('Distribution of Housing Median Age')
axes[1, 1].set_xlabel('Age (years)')

# Ocean proximity value counts
ocean_counts = property_df['ocean_proximity'].value_counts()
axes[1, 2].bar(ocean_counts.index, ocean_counts.values, color='lightyellow', edgecolor='black')
axes[1, 2].set_title('Ocean Proximity Distribution')
axes[1, 2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/01_property_eda.png', dpi=300, bbox_inches='tight')
print("✓ EDA visualization saved")

# ============================================================================
# DATA PREPROCESSING - PROPERTY PRICE
# ============================================================================

print("\n3. DATA PREPROCESSING")
print("-" * 80)

# Handle missing values
property_df_clean = property_df.copy()
print(f"Missing values before handling: \n{property_df_clean.isnull().sum()}")

# Fill missing total_bedrooms with median
if property_df_clean['total_bedrooms'].isnull().sum() > 0:
    property_df_clean['total_bedrooms'].fillna(property_df_clean['total_bedrooms'].median(), inplace=True)
    print("✓ Filled missing total_bedrooms with median")

# Encode categorical variable (ocean_proximity)
le_ocean = LabelEncoder()
property_df_clean['ocean_proximity_encoded'] = le_ocean.fit_transform(property_df_clean['ocean_proximity'])
print(f"✓ Encoded ocean_proximity: {dict(zip(le_ocean.classes_, le_ocean.transform(le_ocean.classes_)))}")

# Create additional features
property_df_clean['rooms_per_household'] = property_df_clean['total_rooms'] / property_df_clean['households']
property_df_clean['population_per_household'] = property_df_clean['population'] / property_df_clean['households']
# Create bedrooms ratio safely
property_df_clean['bedrooms_per_room'] = np.where(
    property_df_clean['total_rooms'] > 0,
    property_df_clean['total_bedrooms'] / property_df_clean['total_rooms'],
    0
)
# Fill any remaining NaN values
property_df_clean = property_df_clean.fillna(0)
print("✓ Created engineered features")

# Prepare data for modeling
X = property_df_clean[['median_income', 'housing_median_age', 'total_rooms', 
                        'total_bedrooms', 'population', 'households', 
                        'ocean_proximity_encoded', 'rooms_per_household',
                        'bedrooms_per_room', 'population_per_household']]
y = property_df_clean['median_house_value']

# Split data
X_train_prop, X_test_prop, y_train_prop, y_test_prop = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler_prop = StandardScaler()
X_train_prop_scaled = scaler_prop.fit_transform(X_train_prop)
X_test_prop_scaled = scaler_prop.transform(X_test_prop)

print(f"✓ Training set size: {X_train_prop_scaled.shape}")
print(f"✓ Testing set size: {X_test_prop_scaled.shape}")

# ============================================================================
# MODEL DEVELOPMENT - PROPERTY PRICE (REGRESSION)
# ============================================================================

print("\n4. MODEL DEVELOPMENT - REGRESSION MODELS")
print("-" * 80)

# Simple Linear Regression
print("\nTraining Simple Linear Regression (using median_income only)...")
X_train_simple = X_train_prop[['median_income']]
X_test_simple = X_test_prop[['median_income']]
X_train_simple_scaled = scaler_prop.fit_transform(X_train_simple)
X_test_simple_scaled = scaler_prop.transform(X_test_simple)

lr_simple = LinearRegression()
lr_simple.fit(X_train_simple_scaled, y_train_prop)
y_pred_simple = lr_simple.predict(X_test_simple_scaled)

# Multiple Linear Regression
print("Training Multiple Linear Regression (using all features)...")
lr_multiple = LinearRegression()
lr_multiple.fit(X_train_prop_scaled, y_train_prop)
y_pred_multiple = lr_multiple.predict(X_test_prop_scaled)

# ============================================================================
# MODEL EVALUATION - PROPERTY PRICE
# ============================================================================

print("\n5. MODEL EVALUATION")
print("-" * 80)

# Simple Linear Regression Metrics
mse_simple = mean_squared_error(y_test_prop, y_pred_simple)
rmse_simple = np.sqrt(mse_simple)
mae_simple = mean_absolute_error(y_test_prop, y_pred_simple)
r2_simple = r2_score(y_test_prop, y_pred_simple)

print("\nSimple Linear Regression Results:")
print(f"  MSE:  ${mse_simple:,.2f}")
print(f"  RMSE: ${rmse_simple:,.2f}")
print(f"  MAE:  ${mae_simple:,.2f}")
print(f"  R²:   {r2_simple:.4f}")

# Multiple Linear Regression Metrics
mse_multiple = mean_squared_error(y_test_prop, y_pred_multiple)
rmse_multiple = np.sqrt(mse_multiple)
mae_multiple = mean_absolute_error(y_test_prop, y_pred_multiple)
r2_multiple = r2_score(y_test_prop, y_pred_multiple)

print("\nMultiple Linear Regression Results:")
print(f"  MSE:  ${mse_multiple:,.2f}")
print(f"  RMSE: ${rmse_multiple:,.2f}")
print(f"  MAE:  ${mae_multiple:,.2f}")
print(f"  R²:   {r2_multiple:.4f}")

# Feature importance for Multiple Linear Regression
feature_importance_prop = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': lr_multiple.coef_
}).sort_values('Coefficient', key=abs, ascending=False)

print("\nFeature Importance (Coefficients):")
print(feature_importance_prop)

# Visualization of Model Performance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Property Price Prediction - Model Performance', fontsize=14, fontweight='bold')

# Actual vs Predicted - Multiple Linear Regression
axes[0].scatter(y_test_prop, y_pred_multiple, alpha=0.5)
axes[0].plot([y_test_prop.min(), y_test_prop.max()], 
             [y_test_prop.min(), y_test_prop.max()], 
             'r--', lw=2)
axes[0].set_xlabel('Actual House Value ($)')
axes[0].set_ylabel('Predicted House Value ($)')
axes[0].set_title(f'Multiple Linear Regression\nR² = {r2_multiple:.4f}')
axes[0].grid(True, alpha=0.3)

# Residuals plot
residuals = y_test_prop - y_pred_multiple
axes[1].scatter(y_pred_multiple, residuals, alpha=0.5)
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted House Value ($)')
axes[1].set_ylabel('Residuals ($)')
axes[1].set_title('Residual Plot')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/02_property_model_performance.png', dpi=300, bbox_inches='tight')
print("\n✓ Model performance visualization saved")

print("\n" + "=" * 80)
print("PART B: CUSTOMER CHURN PREDICTION")
print("=" * 80)

# ============================================================================
# PART B: CUSTOMER CHURN PREDICTION (CLASSIFICATION)
# ============================================================================

# Load data
churn_df = pd.read_csv('/mnt/user-data/uploads/Data_file_-_data_file__1_.csv')

print("\n1. DATA OVERVIEW")
print("-" * 80)
print(f"Dataset shape: {churn_df.shape}")
print(f"\nFirst few rows:")
print(churn_df.head())
print(f"\nData types:\n{churn_df.dtypes}")
print(f"\nMissing values:\n{churn_df.isnull().sum()}")
print(f"\nTarget variable distribution:\n{churn_df['Churn'].value_counts()}")
print(f"Churn rate: {(churn_df['Churn'] == 'Yes').sum() / len(churn_df) * 100:.2f}%")

# ============================================================================
# EXPLORATORY DATA ANALYSIS - CHURN
# ============================================================================

print("\n2. EXPLORATORY DATA ANALYSIS")
print("-" * 80)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Customer Churn Prediction - EDA', fontsize=16, fontweight='bold')

# Churn distribution
churn_counts = churn_df['Churn'].value_counts()
axes[0, 0].bar(churn_counts.index, churn_counts.values, color=['green', 'red'], edgecolor='black')
axes[0, 0].set_title('Churn Distribution')
axes[0, 0].set_ylabel('Count')

# Tenure vs Churn
churn_df['Churn_binary'] = (churn_df['Churn'] == 'Yes').astype(int)
axes[0, 1].scatter(churn_df['tenure'], churn_df['Churn_binary'], alpha=0.3)
axes[0, 1].set_title('Tenure vs Churn')
axes[0, 1].set_xlabel('Tenure (months)')
axes[0, 1].set_ylabel('Churn (1=Yes, 0=No)')

# Monthly charges distribution
axes[0, 2].hist(churn_df['MonthlyCharges'], bins=30, color='skyblue', edgecolor='black')
axes[0, 2].set_title('Distribution of Monthly Charges')
axes[0, 2].set_xlabel('Monthly Charges ($)')

# Internet service type
internet_churn = pd.crosstab(churn_df['InternetService'], churn_df['Churn'])
internet_churn.plot(kind='bar', ax=axes[1, 0], color=['green', 'red'])
axes[1, 0].set_title('Internet Service Type vs Churn')
axes[1, 0].set_ylabel('Count')
axes[1, 0].tick_params(axis='x', rotation=45)

# Contract type
contract_churn = pd.crosstab(churn_df['Contract'], churn_df['Churn'])
contract_churn.plot(kind='bar', ax=axes[1, 1], color=['green', 'red'])
axes[1, 1].set_title('Contract Type vs Churn')
axes[1, 1].set_ylabel('Count')
axes[1, 1].tick_params(axis='x', rotation=45)

# Gender distribution
gender_churn = pd.crosstab(churn_df['gender'], churn_df['Churn'])
gender_churn.plot(kind='bar', ax=axes[1, 2], color=['green', 'red'])
axes[1, 2].set_title('Gender vs Churn')
axes[1, 2].set_ylabel('Count')
axes[1, 2].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/03_churn_eda.png', dpi=300, bbox_inches='tight')
print("✓ EDA visualization saved")

# ============================================================================
# DATA PREPROCESSING - CHURN
# ============================================================================

print("\n3. DATA PREPROCESSING")
print("-" * 80)

churn_df_clean = churn_df.copy()

# Handle missing values (TotalCharges)
churn_df_clean['TotalCharges'] = pd.to_numeric(churn_df_clean['TotalCharges'], errors='coerce')
churn_df_clean['TotalCharges'].fillna(churn_df_clean['TotalCharges'].median(), inplace=True)
print("✓ Handled missing values in TotalCharges")

# Identify categorical columns
categorical_cols = churn_df_clean.select_dtypes(include=['object']).columns.tolist()
categorical_cols.remove('Churn')
if 'customerID' in categorical_cols:
    categorical_cols.remove('customerID')
print(f"Categorical features: {categorical_cols}")

# Encode categorical variables
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    churn_df_clean[col + '_encoded'] = le.fit_transform(churn_df_clean[col])
    label_encoders[col] = le

# Prepare features and target
X_cols = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges'] + [col + '_encoded' for col in categorical_cols]
X_churn = churn_df_clean[X_cols].fillna(0)
y_churn = (churn_df_clean['Churn'] == 'Yes').astype(int)

# Split data
X_train_churn, X_test_churn, y_train_churn, y_test_churn = train_test_split(
    X_churn, y_churn, test_size=0.2, random_state=42, stratify=y_churn
)

# Scale features
scaler_churn = StandardScaler()
X_train_churn_scaled = scaler_churn.fit_transform(X_train_churn)
X_test_churn_scaled = scaler_churn.transform(X_test_churn)

print(f"✓ Training set size: {X_train_churn_scaled.shape}")
print(f"✓ Testing set size: {X_test_churn_scaled.shape}")

# ============================================================================
# MODEL DEVELOPMENT - CHURN (CLASSIFICATION)
# ============================================================================

print("\n4. MODEL DEVELOPMENT - CLASSIFICATION MODELS")
print("-" * 80)

# Logistic Regression
print("Training Logistic Regression...")
lr_churn = LogisticRegression(max_iter=1000, random_state=42)
lr_churn.fit(X_train_churn_scaled, y_train_churn)
y_pred_lr_churn = lr_churn.predict(X_test_churn_scaled)
y_pred_lr_churn_proba = lr_churn.predict_proba(X_test_churn_scaled)[:, 1]

# Decision Tree
print("Training Decision Tree Classifier...")
dt_churn = DecisionTreeClassifier(max_depth=10, random_state=42)
dt_churn.fit(X_train_churn_scaled, y_train_churn)
y_pred_dt_churn = dt_churn.predict(X_test_churn_scaled)
y_pred_dt_churn_proba = dt_churn.predict_proba(X_test_churn_scaled)[:, 1]

# Random Forest
print("Training Random Forest Classifier...")
rf_churn = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_churn.fit(X_train_churn_scaled, y_train_churn)
y_pred_rf_churn = rf_churn.predict(X_test_churn_scaled)
y_pred_rf_churn_proba = rf_churn.predict_proba(X_test_churn_scaled)[:, 1]

# ============================================================================
# MODEL EVALUATION - CHURN
# ============================================================================

print("\n5. MODEL EVALUATION")
print("-" * 80)

def evaluate_classification_model(y_true, y_pred, y_pred_proba, model_name):
    print(f"\n{model_name}:")
    print(f"  Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"  Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"  F1-Score:  {f1_score(y_true, y_pred):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_true, y_pred_proba):.4f}")
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred),
        'ROC-AUC': roc_auc_score(y_true, y_pred_proba)
    }

results_lr = evaluate_classification_model(y_test_churn, y_pred_lr_churn, y_pred_lr_churn_proba, "Logistic Regression")
results_dt = evaluate_classification_model(y_test_churn, y_pred_dt_churn, y_pred_dt_churn_proba, "Decision Tree")
results_rf = evaluate_classification_model(y_test_churn, y_pred_rf_churn, y_pred_rf_churn_proba, "Random Forest")

# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Customer Churn - Confusion Matrices', fontsize=14, fontweight='bold')

models = [
    (y_pred_lr_churn, "Logistic Regression", axes[0]),
    (y_pred_dt_churn, "Decision Tree", axes[1]),
    (y_pred_rf_churn, "Random Forest", axes[2])
]

for pred, name, ax in models:
    cm = confusion_matrix(y_test_churn, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
    ax.set_title(name)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/04_churn_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("\n✓ Confusion matrices visualization saved")

# ROC Curves
fig, ax = plt.subplots(figsize=(10, 6))

fpr_lr, tpr_lr, _ = roc_curve(y_test_churn, y_pred_lr_churn_proba)
fpr_dt, tpr_dt, _ = roc_curve(y_test_churn, y_pred_dt_churn_proba)
fpr_rf, tpr_rf, _ = roc_curve(y_test_churn, y_pred_rf_churn_proba)

ax.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC={roc_auc_score(y_test_churn, y_pred_lr_churn_proba):.3f})', linewidth=2)
ax.plot(fpr_dt, tpr_dt, label=f'Decision Tree (AUC={roc_auc_score(y_test_churn, y_pred_dt_churn_proba):.3f})', linewidth=2)
ax.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={roc_auc_score(y_test_churn, y_pred_rf_churn_proba):.3f})', linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')

ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('Customer Churn - ROC Curves')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/05_churn_roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ ROC curves visualization saved")

# Feature importance
feature_importance_churn = pd.DataFrame({
    'Feature': X_cols,
    'Importance': rf_churn.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Important Features (Random Forest):")
print(feature_importance_churn.head(10))

fig, ax = plt.subplots(figsize=(10, 6))
top_features = feature_importance_churn.head(10)
ax.barh(range(len(top_features)), top_features['Importance'].values)
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'].values)
ax.set_xlabel('Importance')
ax.set_title('Customer Churn - Top 10 Feature Importance (Random Forest)')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/06_churn_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Feature importance visualization saved")

print("\n" + "=" * 80)
print("PART C: EARLY DISEASE DETECTION")
print("=" * 80)

# ============================================================================
# PART C: EARLY DISEASE DETECTION (CLASSIFICATION)
# ============================================================================

# Load data
disease_df = pd.read_csv('/mnt/user-data/uploads/Data_file_-_data_file__2_.csv')

print("\n1. DATA OVERVIEW")
print("-" * 80)
print(f"Dataset shape: {disease_df.shape}")
print(f"\nFirst few rows:")
print(disease_df.head())
print(f"\nData types:\n{disease_df.dtypes}")
print(f"\nMissing values:\n{disease_df.isnull().sum()}")
print(f"\nTarget variable distribution:\n{disease_df['disease'].value_counts()}")
print(f"Disease rate: {(disease_df['disease'] == 1).sum() / len(disease_df) * 100:.2f}%")

# ============================================================================
# EXPLORATORY DATA ANALYSIS - DISEASE
# ============================================================================

print("\n2. EXPLORATORY DATA ANALYSIS")
print("-" * 80)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Early Disease Detection - EDA', fontsize=16, fontweight='bold')

# Disease distribution
disease_counts = disease_df['disease'].value_counts()
axes[0, 0].bar(['No Disease', 'Disease'], [disease_counts[0], disease_counts[1]], 
               color=['green', 'red'], edgecolor='black')
axes[0, 0].set_title('Disease Distribution')
axes[0, 0].set_ylabel('Count')

# Age distribution
axes[0, 1].hist(disease_df['age'], bins=30, color='skyblue', edgecolor='black')
axes[0, 1].set_title('Age Distribution')
axes[0, 1].set_xlabel('Age')

# Systolic BP distribution
axes[0, 2].hist(disease_df['ap_hi'], bins=30, color='lightcoral', edgecolor='black')
axes[0, 2].set_title('Systolic BP Distribution')
axes[0, 2].set_xlabel('Systolic BP (ap_hi)')

# Cholesterol distribution
axes[1, 0].hist(disease_df['cholesterol'], bins=10, color='lightgreen', edgecolor='black')
axes[1, 0].set_title('Cholesterol Distribution')
axes[1, 0].set_xlabel('Cholesterol Level')

# Smoke distribution
smoke_disease = pd.crosstab(disease_df['smoke'], disease_df['disease'])
smoke_disease.plot(kind='bar', ax=axes[1, 1], color=['green', 'red'])
axes[1, 1].set_title('Smoking vs Disease')
axes[1, 1].set_ylabel('Count')
axes[1, 1].set_xticklabels(['No Smoke', 'Smoke'], rotation=0)

# Alcohol distribution
alco_disease = pd.crosstab(disease_df['alco'], disease_df['disease'])
alco_disease.plot(kind='bar', ax=axes[1, 2], color=['green', 'red'])
axes[1, 2].set_title('Alcohol vs Disease')
axes[1, 2].set_ylabel('Count')
axes[1, 2].set_xticklabels(['No Alcohol', 'Alcohol'], rotation=0)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/07_disease_eda.png', dpi=300, bbox_inches='tight')
print("✓ EDA visualization saved")

# ============================================================================
# DATA PREPROCESSING - DISEASE
# ============================================================================

print("\n3. DATA PREPROCESSING")
print("-" * 80)

disease_df_clean = disease_df.copy()

# Handle missing values
print(f"Missing values before handling: \n{disease_df_clean.isnull().sum()}")
for col in disease_df_clean.select_dtypes(include=[np.number]).columns:
    if disease_df_clean[col].isnull().sum() > 0:
        disease_df_clean[col].fillna(disease_df_clean[col].median(), inplace=True)
print("✓ Handled missing values")

# Create derived features
disease_df_clean['bmi'] = disease_df_clean['weight'] / ((disease_df_clean['height'] / 100) ** 2)
disease_df_clean['pulse_pressure'] = disease_df_clean['ap_hi'] - disease_df_clean['ap_lo']
print("✓ Created engineered features (BMI, Pulse Pressure)")

# Prepare features and target
feature_cols = ['age', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 
                'active', 'weight', 'height', 'bmi', 'pulse_pressure']
X_disease = disease_df_clean[feature_cols]
y_disease = disease_df_clean['disease']

# Split data
X_train_disease, X_test_disease, y_train_disease, y_test_disease = train_test_split(
    X_disease, y_disease, test_size=0.2, random_state=42, stratify=y_disease
)

# Scale features
scaler_disease = StandardScaler()
X_train_disease_scaled = scaler_disease.fit_transform(X_train_disease)
X_test_disease_scaled = scaler_disease.transform(X_test_disease)

print(f"✓ Training set size: {X_train_disease_scaled.shape}")
print(f"✓ Testing set size: {X_test_disease_scaled.shape}")

# ============================================================================
# MODEL DEVELOPMENT - DISEASE (CLASSIFICATION)
# ============================================================================

print("\n4. MODEL DEVELOPMENT - CLASSIFICATION MODELS")
print("-" * 80)

# Logistic Regression
print("Training Logistic Regression...")
lr_disease = LogisticRegression(max_iter=1000, random_state=42)
lr_disease.fit(X_train_disease_scaled, y_train_disease)
y_pred_lr_disease = lr_disease.predict(X_test_disease_scaled)
y_pred_lr_disease_proba = lr_disease.predict_proba(X_test_disease_scaled)[:, 1]

# Decision Tree
print("Training Decision Tree Classifier...")
dt_disease = DecisionTreeClassifier(max_depth=10, random_state=42)
dt_disease.fit(X_train_disease_scaled, y_train_disease)
y_pred_dt_disease = dt_disease.predict(X_test_disease_scaled)
y_pred_dt_disease_proba = dt_disease.predict_proba(X_test_disease_scaled)[:, 1]

# Random Forest
print("Training Random Forest Classifier...")
rf_disease = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_disease.fit(X_train_disease_scaled, y_train_disease)
y_pred_rf_disease = rf_disease.predict(X_test_disease_scaled)
y_pred_rf_disease_proba = rf_disease.predict_proba(X_test_disease_scaled)[:, 1]

# ============================================================================
# MODEL EVALUATION - DISEASE
# ============================================================================

print("\n5. MODEL EVALUATION")
print("-" * 80)

results_lr_disease = evaluate_classification_model(y_test_disease, y_pred_lr_disease, y_pred_lr_disease_proba, "Logistic Regression")
results_dt_disease = evaluate_classification_model(y_test_disease, y_pred_dt_disease, y_pred_dt_disease_proba, "Decision Tree")
results_rf_disease = evaluate_classification_model(y_test_disease, y_pred_rf_disease, y_pred_rf_disease_proba, "Random Forest")

# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Early Disease Detection - Confusion Matrices', fontsize=14, fontweight='bold')

models = [
    (y_pred_lr_disease, "Logistic Regression", axes[0]),
    (y_pred_dt_disease, "Decision Tree", axes[1]),
    (y_pred_rf_disease, "Random Forest", axes[2])
]

for pred, name, ax in models:
    cm = confusion_matrix(y_test_disease, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
    ax.set_title(name)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/08_disease_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✓ Confusion matrices visualization saved")

# ROC Curves
fig, ax = plt.subplots(figsize=(10, 6))

fpr_lr, tpr_lr, _ = roc_curve(y_test_disease, y_pred_lr_disease_proba)
fpr_dt, tpr_dt, _ = roc_curve(y_test_disease, y_pred_dt_disease_proba)
fpr_rf, tpr_rf, _ = roc_curve(y_test_disease, y_pred_rf_disease_proba)

ax.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC={roc_auc_score(y_test_disease, y_pred_lr_disease_proba):.3f})', linewidth=2)
ax.plot(fpr_dt, tpr_dt, label=f'Decision Tree (AUC={roc_auc_score(y_test_disease, y_pred_dt_disease_proba):.3f})', linewidth=2)
ax.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={roc_auc_score(y_test_disease, y_pred_rf_disease_proba):.3f})', linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')

ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('Early Disease Detection - ROC Curves')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/09_disease_roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ ROC curves visualization saved")

# Feature importance
feature_importance_disease = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf_disease.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Important Features (Random Forest):")
print(feature_importance_disease.head(10))

fig, ax = plt.subplots(figsize=(10, 6))
top_features = feature_importance_disease.head(10)
ax.barh(range(len(top_features)), top_features['Importance'].values)
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'].values)
ax.set_xlabel('Importance')
ax.set_title('Early Disease Detection - Top 10 Feature Importance (Random Forest)')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/10_disease_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Feature importance visualization saved")

# ============================================================================
# COMPREHENSIVE SUMMARY REPORT
# ============================================================================

print("\n" + "=" * 80)
print("COMPREHENSIVE SUMMARY REPORT")
print("=" * 80)

summary_data = {
    'Part A - Property Price Prediction': {
        'Task': 'Regression',
        'Best Model': 'Multiple Linear Regression',
        'R² Score': f'{r2_multiple:.4f}',
        'RMSE': f'${rmse_multiple:,.2f}',
        'Key Finding': 'Median income is the strongest predictor of house value'
    },
    'Part B - Customer Churn': {
        'Task': 'Classification',
        'Best Model': 'Random Forest',
        'Accuracy': f'{results_rf["Accuracy"]:.4f}',
        'F1-Score': f'{results_rf["F1-Score"]:.4f}',
        'Key Finding': 'Tenure and contract type are critical churn predictors'
    },
    'Part C - Disease Detection': {
        'Task': 'Classification',
        'Best Model': 'Random Forest',
        'Accuracy': f'{results_rf_disease["Accuracy"]:.4f}',
        'F1-Score': f'{results_rf_disease["F1-Score"]:.4f}',
        'Key Finding': f'Top predictor: {feature_importance_disease.iloc[0]["Feature"]}'
    }
}

print("\nProject Summary:")
for project, metrics in summary_data.items():
    print(f"\n{project}")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

print("\n" + "=" * 80)
print("All outputs saved to /mnt/user-data/outputs/")
print("=" * 80)
