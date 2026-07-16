import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set plot styles
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def normalize_car_name(car_name):
    if car_name is None:
        return ''
    if not isinstance(car_name, str):
        car_name = str(car_name)
    return ' '.join(car_name.strip().lower().split())


def format_car_name_display(car_name):
    if car_name is None:
        return ''
    parts = car_name.split()
    formatted_parts = []
    for part in parts:
        if part.isupper() or part.isdigit():
            formatted_parts.append(part)
        else:
            formatted_parts.append(part.capitalize())
    return ' '.join(formatted_parts)


def map_to_brand(car_name):
    name = normalize_car_name(car_name)
    
    # Premium brands
    premium_brands = ['toyota', 'honda', 'hyundai', 'bmw', 'audi', 'mercedes']
    
    # 1. Direct check
    for brand in premium_brands:
        if brand in name:
            return brand
            
    # 2. Model mapping
    toyota_models = ['fortuner', 'innova', 'corolla', 'etios', 'camry', 'land cruiser']
    honda_models = ['city', 'brio', 'amaze', 'jazz', 'activa']
    hyundai_models = ['i20', 'i10', 'eon', 'xcent', 'elantra', 'creta', 'verna']
    
    for model in toyota_models:
        if model in name:
            return 'toyota'
    for model in honda_models:
        if model in name:
            return 'honda'
    for model in hyundai_models:
        if model in name:
            return 'hyundai'
            
    return 'other'

def run_pipeline():
    print("=" * 60)
    print("Task 1: Load Dataset")
    print("=" * 60)
    
    dataset_path = 'assests/car data.csv'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")
        
    # Read CSV
    df = pd.read_csv(dataset_path)
    
    # Display shape
    print(f"Dataset shape: {df.shape}")
    
    # Display column names
    print(f"Columns: {df.columns.tolist()}")
    
    # Display first 10 records
    print("\nFirst 10 records:")
    print(df.head(10))
    
    # Display data types
    print("\nDataset Info:")
    df.info()
    
    # Generate descriptive statistics
    print("\nDescriptive Statistics:")
    print(df.describe())
    
    print("\n" + "=" * 60)
    print("Task 2: Exploratory Data Analysis (EDA)")
    print("=" * 60)
    
    # Check missing values
    missing_vals = df.isnull().sum()
    print(f"Missing values per column:\n{missing_vals}")
    
    # Find duplicate records
    duplicates = df.duplicated().sum()
    print(f"Number of duplicate records: {duplicates}")
    if duplicates > 0:
        print("Duplicate records found, displaying them:")
        print(df[df.duplicated()])
        # We can drop duplicates or leave them based on requirement. 
        # Typically we drop them to avoid leakage, let's keep them or drop them? 
        # Let's drop them to ensure clean ML modeling.
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Shape after dropping duplicates: {df.shape}")
    
    # Create directory for images
    os.makedirs('static/images', exist_ok=True)
    
    # 1. Plot histogram of Selling Price
    plt.figure()
    sns.histplot(df['Selling_Price'], kde=True, color='teal', bins=25)
    plt.title('Distribution of Selling Prices (Lakhs)', fontsize=14, fontweight='bold')
    plt.xlabel('Selling Price (in Lakhs)', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.tight_layout()
    plt.savefig('static/images/selling_price_distribution.png', dpi=150)
    plt.close()
    
    # 2. Plot boxplots (Selling Price vs Categorical columns)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.boxplot(ax=axes[0], x='Fuel_Type', y='Selling_Price', data=df, palette='Set2')
    axes[0].set_title('Selling Price vs Fuel Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Fuel Type')
    axes[0].set_ylabel('Selling Price (Lakhs)')
    
    sns.boxplot(ax=axes[1], x='Transmission', y='Selling_Price', data=df, palette='Set1')
    axes[1].set_title('Selling Price vs Transmission', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Transmission')
    axes[1].set_ylabel('')
    
    sns.boxplot(ax=axes[2], x='Seller_Type', y='Selling_Price', data=df, palette='Pastel1')
    axes[2].set_title('Selling Price vs Seller Type', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Seller Type')
    axes[2].set_ylabel('')
    
    plt.tight_layout()
    plt.savefig('static/images/selling_price_boxplots.png', dpi=150)
    plt.close()
    
    # 3. Plot scatter plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.scatterplot(ax=axes[0], x='Present_Price', y='Selling_Price', data=df, color='coral', alpha=0.7)
    axes[0].set_title('Selling Price vs Present Price', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Present Price (Lakhs)')
    axes[0].set_ylabel('Selling Price (Lakhs)')
    
    sns.scatterplot(ax=axes[1], x='Kms_Driven', y='Selling_Price', data=df, color='dodgerblue', alpha=0.7)
    axes[1].set_title('Selling Price vs Kilometers Driven', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Kilometers Driven')
    axes[1].set_ylabel('')
    
    sns.scatterplot(ax=axes[2], x='Year', y='Selling_Price', data=df, color='forestgreen', alpha=0.7)
    axes[2].set_title('Selling Price vs Year', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Year')
    axes[2].set_ylabel('')
    
    plt.tight_layout()
    plt.savefig('static/images/selling_price_scatters.png', dpi=150)
    plt.close()
    
    # 4. Plot correlation heatmap (numeric columns only)
    plt.figure(figsize=(8, 6))
    numeric_cols = df.select_dtypes(include=[np.number])
    corr = numeric_cols.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title('Correlation Heatmap (Numeric Columns)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('static/images/correlation_heatmap.png', dpi=150)
    plt.close()
    
    print("EDA plots saved in static/images/")
    
    print("\n" + "=" * 60)
    print("Task 3: Feature Engineering")
    print("=" * 60)
    
    # Median Kms_Driven
    median_kms = df['Kms_Driven'].median()
    print(f"Median of Kms_Driven: {median_kms}")
    
    # Feature 1: Car_Age = 2025 - Year
    df['Car_Age'] = 2025 - df['Year']
    
    # Feature 2: Mileage_per_Year = Kms_Driven / (Car_Age + 1)
    df['Mileage_per_Year'] = df['Kms_Driven'] / (df['Car_Age'] + 1)
    
    # Feature 3: Premium_Brand
    df['Brand'] = df['Car_Name'].apply(map_to_brand)
    df['Premium_Brand'] = df['Brand'].apply(lambda x: 1 if x in ['toyota', 'honda', 'hyundai', 'bmw', 'audi', 'mercedes'] else 0)
    
    # Feature 4: High_Mileage
    df['High_Mileage'] = df['Kms_Driven'].apply(lambda x: 1 if x > median_kms else 0)
    
    print("New features created. Head of dataset with new features:")
    print(df[['Car_Name', 'Year', 'Car_Age', 'Mileage_per_Year', 'Brand', 'Premium_Brand', 'High_Mileage']].head())
    
    print("\n" + "=" * 60)
    print("Task 4: Data Transformation")
    print("=" * 60)
    
    categorical_cols = ['Car_Name', 'Fuel_Type', 'Seller_Type', 'Transmission']
    encoders = {}
    
    # Normalize car name values before encoding to make inference robust
    df['Car_Name'] = df['Car_Name'].astype(str).apply(normalize_car_name)

    # Copy dataframe for modeling
    df_encoded = df.copy()
    
    # Fit LabelEncoder for each categorical variable
    for col in categorical_cols:
        le = LabelEncoder()
        # Add a special 'unseen' category to map new user inputs if necessary,
        # but standard is to fit on data. To be safe, we fit on the series.
        df_encoded[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"Encoded '{col}' classes: {le.classes_.tolist()}")
        
    print("\nEncoded dataset head:")
    print(df_encoded.head())
    
    print("\n" + "=" * 60)
    print("Task 5: Train-Test Split")
    print("=" * 60)
    
    # Define features and target
    # Features: Present_Price, Kms_Driven, Owner, Car_Age, Mileage_per_Year, Premium_Brand, High_Mileage
    # And encoded categorical columns
    features_list = [
        'Car_Name', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 
        'Seller_Type', 'Transmission', 'Owner', 
        'Car_Age', 'Mileage_per_Year', 'Premium_Brand', 'High_Mileage'
    ]
    
    X = df_encoded[features_list]
    y = df_encoded['Selling_Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    print("\n" + "=" * 60)
    print("Task 6 & 7 & 8: Model Training, Prediction & Evaluation")
    print("=" * 60)
    
    # Train base Random Forest
    rf_base = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_base.fit(X_train, y_train)
    
    # Predictions
    y_pred_base = rf_base.predict(X_test)
    
    # Calculate metrics
    mae_base = mean_absolute_error(y_test, y_pred_base)
    mse_base = mean_squared_error(y_test, y_pred_base)
    rmse_base = np.sqrt(mse_base)
    r2_base = r2_score(y_test, y_pred_base)
    
    print("Base Random Forest Regressor Evaluation Metrics:")
    print(f"Mean Absolute Error (MAE): {mae_base:.4f} Lakhs")
    print(f"Mean Squared Error (MSE): {mse_base:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse_base:.4f} Lakhs")
    print(f"R² Score: {r2_base:.4f}")
    
    # Print sample predictions vs actuals
    compare_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred_base})
    compare_df['Difference'] = compare_df['Actual'] - compare_df['Predicted']
    print("\nSample predictions vs actuals (first 10):")
    print(compare_df.head(10))
    
    print("\n" + "=" * 60)
    print("Task 9: Hyperparameter Tuning using GridSearchCV")
    print("=" * 60)
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    print("Running GridSearchCV...")
    grid_search = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    best_params = grid_search.best_params_
    best_cv_score = -grid_search.best_score_
    print(f"\nBest parameters found: {best_params}")
    print(f"Best Cross-Validation MSE: {best_cv_score:.4f} (RMSE: {np.sqrt(best_cv_score):.4f})")
    
    # Evaluate tuned model
    best_rf = grid_search.best_estimator_
    y_pred_tuned = best_rf.predict(X_test)
    
    mae_tuned = mean_absolute_error(y_test, y_pred_tuned)
    mse_tuned = mean_squared_error(y_test, y_pred_tuned)
    rmse_tuned = np.sqrt(mse_tuned)
    r2_tuned = r2_score(y_test, y_pred_tuned)
    
    print("\nTuned Random Forest Regressor Evaluation Metrics:")
    print(f"Mean Absolute Error (MAE): {mae_tuned:.4f} Lakhs")
    print(f"Mean Squared Error (MSE): {mse_tuned:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse_tuned:.4f} Lakhs")
    print(f"R² Score: {r2_tuned:.4f}")
    
    print("\n" + "=" * 60)
    print("Task 10: Feature Importance")
    print("=" * 60)
    
    # Get feature importances
    importances = best_rf.feature_importances_
    feat_imp = pd.Series(importances, index=features_list).sort_values(ascending=False)
    print("Feature Importances:")
    print(feat_imp)
    
    # Save feature importance chart
    plt.figure(figsize=(10, 6))
    sns.barplot(x=feat_imp.values, y=feat_imp.index, palette='viridis')
    plt.title('Feature Importances of Tuned Random Forest Regressor', fontsize=14, fontweight='bold')
    plt.xlabel('Relative Importance Value', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.tight_layout()
    plt.savefig('static/images/feature_importances.png', dpi=150)
    plt.close()
    print("Feature importance plot saved in static/images/")
    
    # Save the model and encoders
    os.makedirs('models', exist_ok=True)
    
    car_name_choices = [
        {'value': name, 'label': format_car_name_display(name)}
        for name in sorted(df['Car_Name'].unique().tolist())
    ]

    model_data = {
        'model': best_rf,
        'base_model': rf_base,
        'encoders': encoders,
        'median_kms': median_kms,
        'features_list': features_list,
        'metrics_base': {
            'mae': mae_base,
            'mse': mse_base,
            'rmse': rmse_base,
            'r2': r2_base
        },
        'metrics_tuned': {
            'mae': mae_tuned,
            'mse': mse_tuned,
            'rmse': rmse_tuned,
            'r2': r2_tuned
        },
        'best_params': best_params,
        'unique_car_names': sorted(df['Car_Name'].unique().tolist()),
        'car_name_choices': car_name_choices,
        'unique_fuel_types': sorted(df['Fuel_Type'].unique().tolist()),
        'unique_seller_types': sorted(df['Seller_Type'].unique().tolist()),
        'unique_transmissions': sorted(df['Transmission'].unique().tolist()),
        'unique_owners': sorted(df['Owner'].unique().tolist())
    }
    
    joblib.dump(model_data, 'models/model_data.joblib')
    print("Saved model_data.joblib in models/")
    print("Training process finished successfully!")
    print("=" * 60)

if __name__ == '__main__':
    run_pipeline()
