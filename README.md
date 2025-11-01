# AI Data Quality Agent

An intelligent agent that scans datasets for missing, inconsistent, or duplicate data and generates natural language reports on data health using Pandas, Great Expectations, and GPT-4.

## Features

- **Missing Data Detection**: Identifies null values and missing data patterns
- **Duplicate Detection**: Finds duplicate records and calculates percentages
- **Data Consistency Checks**: Analyzes data types and value consistency
- **Great Expectations Integration**: Runs automated data validation suites
- **AI-Powered Reports**: Generates natural language reports using GPT-4

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from data_quality_agent import DataQualityAgent
import pandas as pd

# Initialize agent with OpenAI API key
agent = DataQualityAgent(openai_api_key="your_api_key_here")

# Load your dataset
df = pd.read_csv("your_data.csv")

# Generate complete analysis and report
report = agent.analyze_and_report(df, "Your Dataset Name")
print(report)
```

## Configuration

1. Set your OpenAI API key in the agent initialization
2. Ensure your dataset is loaded as a pandas DataFrame
3. Run the analysis to get comprehensive data quality insights

## Example Output

The agent provides detailed analysis including:
- Executive summary of data health
- Missing data statistics and patterns
- Duplicate record analysis
- Data type consistency checks
- Great Expectations validation results
- Actionable recommendations for data quality improvement