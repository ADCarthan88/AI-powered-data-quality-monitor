import pandas as pd
import great_expectations as gx
from great_expectations.core import ExpectationSuite
import openai
from typing import Dict, List, Any
import json

class DataQualityAgent:
    def __init__(self, openai_api_key: str):
        """Initialize the AI agent with OpenAI API key."""
        openai.api_key = openai_api_key
        self.context = gx.get_context()
        
    def scan_dataset(self, df: pd.DataFrame, dataset_name: str = "dataset") -> Dict[str, Any]:
        """Scan dataset for missing, inconsistent, and duplicate data."""
        results = {
            'dataset_name': dataset_name,
            'shape': df.shape,
            'missing_data': self._check_missing_data(df),
            'duplicates': self._check_duplicates(df),
            'data_types': self._check_data_consistency(df),
            'great_expectations_results': self._run_great_expectations(df, dataset_name)
        }
        return results
    
    def _check_missing_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check for missing data patterns."""
        missing_counts = df.isnull().sum()
        missing_percentages = (missing_counts / len(df)) * 100
        
        return {
            'total_missing': missing_counts.sum(),
            'columns_with_missing': missing_counts[missing_counts > 0].to_dict(),
            'missing_percentages': missing_percentages[missing_percentages > 0].to_dict()
        }
    
    def _check_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check for duplicate records."""
        duplicate_rows = df.duplicated().sum()
        duplicate_percentage = (duplicate_rows / len(df)) * 100
        
        return {
            'duplicate_rows': duplicate_rows,
            'duplicate_percentage': duplicate_percentage,
            'unique_rows': len(df) - duplicate_rows
        }
    
    def _check_data_consistency(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check data type consistency and potential issues."""
        type_info = {}
        for col in df.columns:
            type_info[col] = {
                'dtype': str(df[col].dtype),
                'unique_values': df[col].nunique(),
                'sample_values': df[col].dropna().head(3).tolist()
            }
        return type_info
    
    def _run_great_expectations(self, df: pd.DataFrame, dataset_name: str) -> Dict[str, Any]:
        """Run Great Expectations validation suite."""
        try:
            # Create datasource and asset
            datasource = self.context.sources.add_pandas(f"{dataset_name}_source")
            asset = datasource.add_dataframe_asset(f"{dataset_name}_asset")
            batch_request = asset.build_batch_request(dataframe=df)
            
            # Create expectation suite
            suite = self.context.add_expectation_suite(f"{dataset_name}_suite")
            
            # Add basic expectations
            validator = self.context.get_validator(batch_request=batch_request, expectation_suite=suite)
            
            # Basic expectations
            for col in df.columns:
                if df[col].dtype in ['int64', 'float64']:
                    validator.expect_column_values_to_not_be_null(col)
                    validator.expect_column_values_to_be_between(col, min_value=df[col].min(), max_value=df[col].max())
            
            # Run validation
            results = validator.validate()
            
            return {
                'success': results.success,
                'statistics': results.statistics,
                'failed_expectations': len([r for r in results.results if not r.success])
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def generate_report(self, scan_results: Dict[str, Any]) -> str:
        """Generate natural language report using GPT-4."""
        prompt = f"""
        Analyze the following data quality scan results and write a comprehensive, professional report in natural language.
        Focus on data health, issues found, and actionable recommendations.
        
        Dataset: {scan_results['dataset_name']}
        Shape: {scan_results['shape']}
        
        Missing Data Analysis:
        {json.dumps(scan_results['missing_data'], indent=2)}
        
        Duplicate Analysis:
        {json.dumps(scan_results['duplicates'], indent=2)}
        
        Data Types and Consistency:
        {json.dumps(scan_results['data_types'], indent=2)}
        
        Great Expectations Results:
        {json.dumps(scan_results['great_expectations_results'], indent=2)}
        
        Please provide:
        1. Executive summary of data health
        2. Detailed findings for each issue type
        3. Risk assessment and priority recommendations
        4. Specific actions to improve data quality
        
        Write in a clear, professional tone suitable for both technical and business stakeholders.
        """
        
        try:
            response = openai.ChatCompletion.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are a data quality expert who writes clear, actionable reports on dataset health and quality issues."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.3
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating report: {str(e)}"
    
    def analyze_and_report(self, df: pd.DataFrame, dataset_name: str = "dataset") -> str:
        """Complete analysis pipeline: scan dataset and generate report."""
        scan_results = self.scan_dataset(df, dataset_name)
        report = self.generate_report(scan_results)
        return report

# Example usage
if __name__ == "__main__":
    # Initialize agent
    agent = DataQualityAgent(openai_api_key="<your_openai_api_key>")
    
    # Load sample dataset
    df = pd.read_csv("sample_data.csv")  # Replace with your dataset
    
    # Generate complete analysis and report
    report = agent.analyze_and_report(df, "Sample Dataset")
    print(report)