import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("HOUSE PRICE PREDICTION - REAL ESTATE REGRESSION MODEL")

## Task 1:

print("TASK 1: CREATE DATASET AND BUILD REGRESSION MODEL")

np.random.seed(42)

print("\n create synthetic real estate dataset..")

n_samples = 100

area_sqft = np.random.randint(800, 3000, n_samples)

num_bedrooms = np.random.randint(1, 6, n_samples)

age_years = np.random.randint(0, 31, n_samples)


price_lakhs = ( 20 + (area_sqft * 0.03) + (num_bedrooms * 5) + (-age_years * 0.5) + np.random.normal(0, 5, n_samples))

df = pd.DataFrame({
    'area_sqft': area_sqft,
    'num_bedrooms': num_bedrooms,
    'age_years': age_years,
    'price_lakhs': price_lakhs})

df = pd.DataFrame({
    'area_sqft': area_sqft,
    'num_bedrooms': num_bedrooms,
    'age_years' : age_years,
    'price_lakhs': price_lakhs
})

print(f" Dataset ceated : {len(df)} record, {len(df.columns)} columns")
print(f"\n First 5 records:")
print(df.head())

print(f"\n Dataset statistics:")
print(df.describe())

x = df[['area_sqft', 'num_bedrooms', 'age_years']]
y = df['price_lakhs']

x_train , x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state = 42)

model = LinearRegression()
model.fit(x_train, y_train)

print(" Model trained successfully.")

print("Model Parameters")

print(f"\n Intercept (β₀): ₹{model.intercept_:.2f} lakhs")
print("\n This is the base price when all features are zero.")

print(f"\n Cofficients (β₁, β₂, β₃):")
print("=" * 80)

features_names = ['area_sqft', 'num_bedrooms', 'age_years']
for feature, coef in zip(features_names, model.coef_):
    print(f" {feature:15} : {coef:+.4f}")

print("\n Interpretation of coefficients:")
print(f" For every 1 sqft increase in area the price increases by ₹{model.coef_[0]:.4f} lakhs")
print(f" For every 1 additional bedroom the price incerses by ₹{model.coef_[1]:.4f} lakhs") 
print(f" For every 1 year increase in age the price decreases by ₹{model.coef_[2]:.4f} lakhs")

y_pred = model.predict(x_test)
 
# Display first 5 actual vs predicted values

print("FIRST 5 PREDICTIONS: ACTUAL vs PREDICTED")

comparison_df = pd.DataFrame({
    'Actual Price (₹ lakhs)': y_test.values[:5],
    'Predicted Price (₹ lakhs)': y_pred[:5],
    'Difference (₹ lakhs)': y_test.values[:5] - y_pred[:5]
})
 
print(comparison_df.to_string(index=False))
 
print("\n Task 1 Complete")


### Task 2:

print("TASK 2: MODEL EVALUATION METRICS")

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n Model Performance Metrics:")

 
print(f"\n1. MAE (Mean Absolute Error):     ₹{mae:.2f} lakhs")
print(f"2. RMSE (Root Mean Squared Error): ₹{rmse:.2f} lakhs")
print(f"3. R² (R-squared):                  {r2:.4f}")

if r2 > 0.9:
    print(f" EXCELLENT MODEL: R² = {r2:.4f} indicates the model captures pricing patterns very well!")
elif r2 > 0.7:
    print(f" GOOD MODEL: R² = {r2:.4f} indicates the model performs well for most predictions.")
elif r2 > 0.5:
    print(f"  MODERATE MODEL: R² = {r2:.4f} indicates the model captures some patterns but could be improved.")
else:
    print(f"POOR MODEL: R² = {r2:.4f} indicates the model needs significant improvement.")

print("\n Task 2 completed")



### Task 3:
print("TASK 3: RESIDUAL ANALYSIS")

residuals = y_test - y_pred
 
print(f"\n Residual Statistics:")
print("-" * 80)
print(f"  Mean residual:     {residuals.mean():.4f} lakhs")
print(f"  Std Dev:           {residuals.std():.4f} lakhs")
print(f"  Min residual:      {residuals.min():.4f} lakhs")
print(f"  Max residual:      {residuals.max():.4f} lakhs")
print(f"  Number of residuals: {len(residuals)}")

print("\n Creating residual histogram...")
 
plt.figure(figsize=(10, 6))
 
# Plot histogram
plt.hist(residuals, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
 

plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Perfect Prediction (residual=0)')

plt.title('Distribution of Residuals (Prediction Errors)', fontsize=14, fontweight='bold')
plt.xlabel('Residual (Actual - Predicted) in ₹ lakhs', fontsize=12)
plt.ylabel('Frequency (Number of Houses)', fontsize=12)
plt.legend()
plt.grid(axis='y', alpha=0.3)
 

plt.tight_layout()
plt.savefig('residuals_histogram.png', dpi=300, bbox_inches='tight')
print("✓ Histogram saved as 'residuals_histogram.png'")
 
plt.show()

print("WHAT IS A RESIDUAL AND WHAT DOES THE HISTOGRAM TELL US?")

mean_residual = residuals.mean()
std_residual = residuals.std()
 
print(f"Mean of residuals: {mean_residual:.4f} lakhs")
print(f"Std Dev of residuals: {std_residual:.4f} lakhs\n")
 
if abs(mean_residual) < 1:
    print(" CENTERED AROUND ZERO:")
    print("   The mean residual is close to 0, meaning the model is not systematically")
    print("   over-predicting or under-predicting. This is GOOD!")
else:
    print("  NOT CENTERED:")
    print(f"   The mean residual is {mean_residual:.2f} lakhs, suggesting systematic bias.")
 
print("\n SHAPE ANALYSIS:")

print("\n Task 3 completed")