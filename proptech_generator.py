import pandas as pd
import numpy as np

def generate_proptech_data(samples=1000):
    np.random.seed(42)
    
    data = {
        'credit_score': np.random.randint(500, 850, samples),
        'monthly_income': np.random.randint(2000, 15000, samples),
        'max_rent': np.random.randint(1000, 5000, samples),
        'employment_years': np.random.randint(0, 20, samples),
        'prior_evictions': np.random.choice([0, 1], samples, p=[0.95, 0.05])
    }
    
    df = pd.DataFrame(data)
    
    # Simple logic for "likelihood to sign"
    # Likelihood increases with income/rent ratio and credit score
    score = (df['monthly_income'] / df['max_rent']) * 20 + (df['credit_score'] / 100) * 10
    score = score - (df['prior_evictions'] * 50)
    
    df['signed_lease'] = (score > score.median()).astype(int)
    
    return df

if __name__ == "__main__":
    df = generate_proptech_data()
    df.to_csv('synthetic_leads.csv', index=False)
    print("Generated synthetic_leads.csv with 1000 samples.")
