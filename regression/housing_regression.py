# Program Prediksi Harga Rumah menggunakan Ridge Regression
# Dataset: California Housing dataset dari scikit-learn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=== PROGRAM PREDIKSI HARGA RUMAH CALIFORNIA DENGAN RIDGE REGRESSION ===\n")
    
    # 1. Load dataset
    print("1. Loading dataset California Housing...")
    housing = fetch_california_housing()
    X = housing.data  # 8 fitur: income, house age, rooms, bedrooms, dll
    y = housing.target  # Target: median house value (dalam $100k)
    
    # Informasi dataset
    print(f"Jumlah sampel: {X.shape[0]:,}")
    print(f"Jumlah fitur: {X.shape[1]}")
    print(f"Nama fitur: {housing.feature_names}")
    print(f"Target: Median house value (dalam $100,000)")
    print(f"Range harga: ${y.min()*100:.0f}k - ${y.max()*100:.0f}k")
    
    # 2. Explorasi data
    print("\n2. Explorasi Data:")
    df = pd.DataFrame(X, columns=housing.feature_names)
    df['target'] = y
    
    print("Statistik deskriptif:")
    print(df.describe().round(2))
    
    print(f"\nDistribusi harga:")
    print(f"Rata-rata: ${y.mean()*100:.0f}k")
    print(f"Median: ${np.median(y)*100:.0f}k")
    print(f"Std Dev: ${y.std()*100:.0f}k")
    
    # Cek missing values dan outliers
    print(f"\nMissing values: {df.isnull().sum().sum()}")
    print(f"Outliers (harga > $500k): {(y > 5).sum()} sampel ({(y > 5).mean()*100:.1f}%)")
    
    # 3. Korelasi analysis
    print("\n3. Analisis Korelasi dengan Target:")
    correlations = df.corr()['target'].sort_values(key=abs, ascending=False)[1:]  # Exclude target itself
    print(correlations.round(4))
    
    # 4. Split data
    print("\n4. Membagi data (80% training, 20% testing)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training set: {X_train.shape[0]:,} sampel")
    print(f"Test set: {X_test.shape[0]:,} sampel")
    
    # 5. Feature scaling
    print("\n5. Standardisasi fitur...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 6. Model comparison: Linear vs Ridge vs Lasso
    print("\n6. Perbandingan Model Regresi:")
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(random_state=42),
        'Lasso Regression': Lasso(random_state=42, max_iter=1000)
    }
    
    results = {}
    
    for name, model in models.items():
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, 
                                   cv=5, scoring='neg_mean_squared_error')
        cv_rmse = np.sqrt(-cv_scores)
        
        # Fit and predict
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'CV_RMSE_mean': cv_rmse.mean(),
            'CV_RMSE_std': cv_rmse.std(),
            'Test_RMSE': rmse,
            'Test_MAE': mae,
            'Test_R2': r2,
            'model': model
        }
        
        print(f"\n{name}:")
        print(f"  CV RMSE: {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}")
        print(f"  Test RMSE: {rmse:.4f} (${rmse*100:.0f}k)")
        print(f"  Test MAE: {mae:.4f} (${mae*100:.0f}k)")
        print(f"  Test R²: {r2:.4f}")
    
    # 7. Hyperparameter tuning untuk Ridge
    print("\n7. Hyperparameter Tuning untuk Ridge Regression...")
    
    # Grid search untuk alpha (regularization parameter)
    param_grid = {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
    
    ridge_grid = GridSearchCV(
        Ridge(random_state=42),
        param_grid,
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )
    
    ridge_grid.fit(X_train_scaled, y_train)
    
    print(f"Best alpha: {ridge_grid.best_params_['alpha']}")
    print(f"Best CV score: {np.sqrt(-ridge_grid.best_score_):.4f}")
    
    # 8. Final model dengan best parameters
    print("\n8. Model Final (Ridge dengan alpha optimal):")
    best_ridge = ridge_grid.best_estimator_
    y_pred_final = best_ridge.predict(X_test_scaled)
    
    # Final metrics
    final_mse = mean_squared_error(y_test, y_pred_final)
    final_rmse = np.sqrt(final_mse)
    final_mae = mean_absolute_error(y_test, y_pred_final)
    final_r2 = r2_score(y_test, y_pred_final)
    
    print(f"Final RMSE: {final_rmse:.4f} (${final_rmse*100:.0f}k)")
    print(f"Final MAE: {final_mae:.4f} (${final_mae*100:.0f}k)")
    print(f"Final R²: {final_r2:.4f}")
    
    # 9. Feature importance analysis
    print("\n9. Analisis Koefisien Model (Feature Importance):")
    feature_importance = pd.DataFrame({
        'feature': housing.feature_names,
        'coefficient': best_ridge.coef_,
        'abs_coefficient': np.abs(best_ridge.coef_)
    }).sort_values('abs_coefficient', ascending=False)
    
    print(feature_importance.round(4))
    
    # 10. Residual analysis
    print("\n10. Analisis Residual:")
    residuals = y_test - y_pred_final
    
    print(f"Mean residual: {residuals.mean():.4f}")
    print(f"Std residual: {residuals.std():.4f}")
    print(f"Residual range: {residuals.min():.4f} to {residuals.max():.4f}")
    
    # 11. Visualisasi
    print("\n11. Membuat visualisasi...")
    
    try:
        plt.figure(figsize=(16, 12))
        
        # Plot 1: Correlation heatmap
        plt.subplot(2, 4, 1)
        correlation_matrix = df.corr()
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, square=True)
        plt.title('Correlation Matrix')
        
        # Plot 2: Target distribution
        plt.subplot(2, 4, 2)
        plt.hist(y, bins=50, alpha=0.7, edgecolor='black')
        plt.xlabel('House Value ($100k)')
        plt.ylabel('Frequency')
        plt.title('Distribution of House Prices')
        
        # Plot 3: Feature importance
        plt.subplot(2, 4, 3)
        plt.barh(feature_importance['feature'], feature_importance['abs_coefficient'])
        plt.xlabel('Absolute Coefficient')
        plt.title('Feature Importance (Ridge)')
        
        # Plot 4: Actual vs Predicted
        plt.subplot(2, 4, 4)
        plt.scatter(y_test, y_pred_final, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Price ($100k)')
        plt.ylabel('Predicted Price ($100k)')
        plt.title(f'Actual vs Predicted (R² = {final_r2:.3f})')
        
        # Plot 5: Residuals vs Predicted
        plt.subplot(2, 4, 5)
        plt.scatter(y_pred_final, residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Price ($100k)')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        
        # Plot 6: Residual distribution
        plt.subplot(2, 4, 6)
        plt.hist(residuals, bins=50, alpha=0.7, edgecolor='black')
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title('Residual Distribution')
        
        # Plot 7: Alpha tuning curve
        plt.subplot(2, 4, 7)
        alphas = param_grid['alpha']
        scores = []
        for alpha in alphas:
            ridge_temp = Ridge(alpha=alpha, random_state=42)
            cv_scores_temp = cross_val_score(ridge_temp, X_train_scaled, y_train, 
                                           cv=5, scoring='neg_mean_squared_error')
            scores.append(np.sqrt(-cv_scores_temp.mean()))
        
        plt.plot(alphas, scores, 'bo-')
        plt.xscale('log')
        plt.xlabel('Alpha (log scale)')
        plt.ylabel('CV RMSE')
        plt.title('Ridge Alpha Tuning')
        plt.axvline(x=ridge_grid.best_params_['alpha'], color='r', linestyle='--', 
                   label=f"Best α = {ridge_grid.best_params_['alpha']}")
        plt.legend()
        
        # Plot 8: Model comparison
        plt.subplot(2, 4, 8)
        model_names = list(results.keys())
        rmse_scores = [results[name]['Test_RMSE'] for name in model_names]
        colors = ['blue', 'green', 'orange']
        
        bars = plt.bar(model_names, rmse_scores, color=colors, alpha=0.7)
        plt.ylabel('Test RMSE')
        plt.title('Model Comparison')
        plt.xticks(rotation=45)
        
        # Add value labels on bars
        for bar, score in zip(bars, rmse_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Visualisasi tidak dapat ditampilkan: {e}")
    
    # 12. Prediksi contoh rumah baru
    print("\n12. Contoh Prediksi Harga Rumah Baru:")
    
    # Contoh rumah dengan karakteristik tertentu
    example_house = np.array([[
        8.3252,    # MedInc (median income)
        41.0,      # HouseAge
        6.984,     # AveRooms
        1.024,     # AveBedrms  
        322.0,     # Population
        2.556,     # AveOccup
        37.88,     # Latitude
        -122.23    # Longitude (San Francisco area)
    ]])
    
    example_scaled = scaler.transform(example_house)
    predicted_price = best_ridge.predict(example_scaled)[0]
    
    print("Karakteristik rumah contoh:")
    for i, feature in enumerate(housing.feature_names):
        print(f"  {feature}: {example_house[0][i]}")
    
    print(f"\nPrediksi harga: ${predicted_price*100:.0f},000")
    
    # Confidence interval (rough estimate)
    prediction_std = final_rmse
    lower_bound = (predicted_price - 1.96 * prediction_std) * 100
    upper_bound = (predicted_price + 1.96 * prediction_std) * 100
    
    print(f"95% Confidence Interval: ${lower_bound:.0f}k - ${upper_bound:.0f}k")
    
    # 13. Summary dan insights
    print(f"\n=== RINGKASAN & INSIGHTS ===")
    print(f"• Model terbaik: Ridge Regression dengan α = {ridge_grid.best_params_['alpha']}")
    print(f"• Akurasi prediksi (R²): {final_r2:.3f} ({final_r2*100:.1f}% variance explained)")
    print(f"• Error rata-rata: ±${final_mae*100:.0f}k (MAE)")
    print(f"• RMSE: ${final_rmse*100:.0f}k")
    
    print(f"\nFaktor paling berpengaruh terhadap harga:")
    for i in range(min(3, len(feature_importance))):
        feat = feature_importance.iloc[i]
        direction = "positif" if feat['coefficient'] > 0 else "negatif"
        print(f"  {i+1}. {feat['feature']} (pengaruh {direction})")
    
    print(f"\n• Ridge regression membantu mengatasi overfitting dibanding Linear Regression")
    print(f"• Model dapat digunakan untuk estimasi harga rumah dengan akurasi yang wajar")
    
    print("\n=== PROGRAM SELESAI ===")

if __name__ == "__main__":
    main()
