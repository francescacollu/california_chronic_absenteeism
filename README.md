# California Chronic Absenteeism Analysis

A data journalism project analyzing chronic absenteeism patterns in California schools and their relationship with socioeconomic factors.

## Project Overview

This project explores:
- Chronic absenteeism rates across California schools (2023-24)
- Relationship between absenteeism and free/reduced price meal eligibility
- County-level and school-type variations
- Key findings for data journalism stories

## Data Sources

- `school_chronicabsenteeism24.csv`: School-level chronic absenteeism data
- `free_reduced_price_meals_24.csv`: School-level socioeconomic indicators

## Setup

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Run the analysis:
```bash
python3 analyze_absenteeism.py
```

## What the Analysis Does

1. **Data Loading**: Loads both datasets and provides overview statistics
2. **Data Exploration**: Examines data quality, missing values, and key variables
3. **Data Merging**: Combines datasets on school identifiers
4. **Visualizations**: Creates interactive plots showing:
   - Correlation between poverty and absenteeism
   - Absenteeism rates by school type
   - County-level patterns
5. **Summary Statistics**: Generates key findings for journalism stories

## Key Features

- Interactive Plotly visualizations
- Comprehensive data quality checks
- Ready-to-use statistics for stories
- Identifies highest-risk schools and counties

## Output

The script generates:
- Console output with detailed statistics
- Interactive HTML visualizations
- Correlation analysis
- Top/bottom performing schools lists
- County-level comparisons

Perfect for data journalism projects requiring evidence-based reporting on educational equity issues.

