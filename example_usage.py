import pandas as pd
import numpy as np
from data_quality_agent import DataQualityAgent

# Create sample dataset with quality issues
def create_sample_data():
    """Create sample dataset with intentional quality issues for testing."""
    np.random.seed(42)
    
    data = {
        'id': range(1, 1001),
        'name': ['User_' + str(i) for i in range(1, 1001)],
        'age': np.random.randint(18, 80, 1000),
        'email': ['user' + str(i) + '@example.com' for i in range(1, 1001)],
        'salary': np.random.randint(30000, 120000, 1000)
    }
    
    df = pd.DataFrame(data)
    
    # Introduce missing values
    df.loc[50:60, 'age'] = np.nan
    df.loc[100:110, 'email'] = np.nan
    df.loc[200:205, 'salary'] = np.nan
    
    # Introduce duplicates
    df = pd.concat([df, df.iloc[0:10]], ignore_index=True)
    
    # Introduce inconsistent data
    df.loc[500:510, 'age'] = -1  # Invalid ages
    
    return df

def main():
    # Create sample data
    df = create_sample_data()
    print(f"Created sample dataset with shape: {df.shape}")
    
    # Initialize agent (replace with your OpenAI API key)
    agent = DataQualityAgent(openai_api_key="<your_openai_api_key>")
    
    # Run complete analysis
    print("\nRunning data quality analysis...")
    
    # Get scan results
    scan_results = agent.scan_dataset(df, "Sample User Dataset")
    
    print("\nScan Results Summary:")
    print(f"Missing data issues: {scan_results['missing_data']['total_missing']}")
    print(f"Duplicate rows: {scan_results['duplicates']['duplicate_rows']}")
    print(f"Great Expectations validation: {scan_results['great_expectations_results'].get('success', 'Error')}")
    
    # Generate natural language report
    print("\nGenerating AI-powered report...")
    report = agent.generate_report(scan_results)
    
    print("\n" + "="*50)
    print("DATA QUALITY REPORT")
    print("="*50)
    print(report)

if __name__ == "__main__":
    main()