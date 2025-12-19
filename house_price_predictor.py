import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

class HousePricePredictor:
    def __init__(self):
        self.model = LinearRegression()
        self.is_trained = False
        
    def generate_sample_data(self, n_samples=1000):
        """Generate synthetic house data for demonstration"""
        np.random.seed(42)
        
        # Generate features
        square_footage = np.random.normal(2000, 500, n_samples)
        square_footage = np.clip(square_footage, 800, 5000)  # Realistic range
        
        bedrooms = np.random.randint(1, 6, n_samples)
        bathrooms = np.random.randint(1, 4, n_samples)
        
        # Generate prices with realistic relationships
        # Base price influenced by square footage, bedrooms, and bathrooms
        price = (
            square_footage * 150 +  # $150 per sq ft
            bedrooms * 10000 +      # $10k per bedroom
            bathrooms * 15000 +     # $15k per bathroom
            np.random.normal(0, 20000, n_samples)  # Random noise
        )
        
        # Ensure positive prices
        price = np.clip(price, 50000, 1000000)
        
        return pd.DataFrame({
            'square_footage': square_footage,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'price': price
        })
    
    def train(self, data):
        """Train the linear regression model"""
        # Prepare features and target
        X = data[['square_footage', 'bedrooms', 'bathrooms']]
        y = data['price']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Store test data for evaluation
        self.X_test = X_test
        self.y_test = y_test
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Model Training Complete!")
        print(f"Mean Squared Error: ${mse:,.2f}")
        print(f"R² Score: {r2:.4f}")
        print(f"Root Mean Squared Error: ${np.sqrt(mse):,.2f}")
        
        return {
            'mse': mse,
            'r2': r2,
            'rmse': np.sqrt(mse)
        }
    
    def predict(self, square_footage, bedrooms, bathrooms):
        """Predict house price for given features"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Create DataFrame with proper feature names to avoid warning
        features = pd.DataFrame({
            'square_footage': [square_footage],
            'bedrooms': [bedrooms],
            'bathrooms': [bathrooms]
        })
        prediction = self.model.predict(features)[0]
        
        return prediction
    
    def get_feature_importance(self):
        """Get the coefficients (feature importance) of the model"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        features = ['square_footage', 'bedrooms', 'bathrooms']
        coefficients = self.model.coef_
        intercept = self.model.intercept_
        
        print("Linear Regression Coefficients:")
        print(f"Intercept: ${intercept:,.2f}")
        for feature, coef in zip(features, coefficients):
            print(f"{feature}: ${coef:,.2f}")
        
        return dict(zip(features, coefficients))
    
    def plot_predictions(self):
        """Plot actual vs predicted prices"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        y_pred = self.model.predict(self.X_test)
        
        plt.figure(figsize=(10, 6))
        plt.scatter(self.y_test, y_pred, alpha=0.6)
        plt.plot([self.y_test.min(), self.y_test.max()], 
                [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Price ($)')
        plt.ylabel('Predicted Price ($)')
        plt.title('Actual vs Predicted House Prices')
        plt.grid(True, alpha=0.3)
        
        # Format axes as currency
        plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        plt.tight_layout()
        plt.show()

def main():
    # Create predictor instance
    predictor = HousePricePredictor()
    
    # Generate sample data
    print("Generating sample house data...")
    data = predictor.generate_sample_data(1000)
    
    # Display data info
    print(f"\nDataset shape: {data.shape}")
    print("\nFirst few rows:")
    print(data.head())
    
    print("\nDataset statistics:")
    print(data.describe())
    
    # Train the model
    print("\nTraining linear regression model...")
    metrics = predictor.train(data)
    
    # Show feature importance
    print("\n" + "="*50)
    predictor.get_feature_importance()
    
    # Make sample predictions
    print("\n" + "="*50)
    print("Sample Predictions:")
    
    test_cases = [
        (1500, 3, 2),  # 1500 sq ft, 3 bed, 2 bath
        (2500, 4, 3),  # 2500 sq ft, 4 bed, 3 bath
        (1200, 2, 1),  # 1200 sq ft, 2 bed, 1 bath
        (3000, 5, 4),  # 3000 sq ft, 5 bed, 4 bath
    ]
    
    for sq_ft, beds, baths in test_cases:
        price = predictor.predict(sq_ft, beds, baths)
        print(f"{sq_ft} sq ft, {beds} bed, {baths} bath → ${price:,.2f}")
    
    # Plot results
    print("\nGenerating prediction plot...")
    predictor.plot_predictions()

if __name__ == "__main__":
    main()