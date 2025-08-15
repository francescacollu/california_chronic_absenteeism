#!/usr/bin/env python3

import pandas as pd
import numpy as np

def load_data():
    """Load the cleaned dataset created via SQL"""
    print("Loading cleaned dataset...")
    
    # Load your pre-cleaned and joined dataset
    df = pd.read_csv('data/tot_absenteeism_with_poverty.csv')
    print(f"Cleaned dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print("✅ Data already joined and filtered via SQL!")
    
    return df

def explore_and_clean_data(df):
    """Explore and clean the pre-joined dataset"""
    print("\n" + "="*60)
    print("CLEANED DATASET OVERVIEW")
    print("="*60)
    
    print("\nDataset Info:")
    print(f"Shape: {df.shape}")
    print(f"Sample columns: {list(df.columns)[:10]}...")
    
    print("\nMissing Values in Key Columns:")
    key_cols = ['ChronicAbsenteeismRate', 'Percent_Eligible_FRPM_K_12', 'School_Name', 'County_Name']
    missing = df[key_cols].isnull().sum()
    print(missing[missing > 0])
    
    print("\nTop 10 Counties by Number of Schools:")
    print(df['County_Name'].value_counts().head(10))
    
    # Clean the data
    print("\n" + "="*60)
    print("CLEANING DATA")
    print("="*60)
    
    # Convert chronic absenteeism rate (handle asterisks)
    df['ChronicAbsenteeismRate_clean'] = pd.to_numeric(
        df['ChronicAbsenteeismRate'].replace('*', None), 
        errors='coerce'
    )
    
    # Convert FRPM percentage  
    df['FRPM_Rate'] = df['Percent_Eligible_FRPM_K_12'].str.replace('%', '').astype(float)
    
    # Remove schools with missing data
    df_clean = df.dropna(subset=['ChronicAbsenteeismRate_clean', 'FRPM_Rate']).copy()
    
    print(f"Original schools: {len(df):,}")
    print(f"Schools with complete data: {len(df_clean):,}")
    print(f"Data completeness: {len(df_clean)/len(df)*100:.1f}%")
    
    print(f"\nChronic Absenteeism Rate Statistics:")
    print(df_clean['ChronicAbsenteeismRate_clean'].describe())
    
    print(f"\nFRPM Rate Statistics:")
    print(df_clean['FRPM_Rate'].describe())
    
    return df_clean

# Old explore_meals_data function removed - no longer needed with pre-joined data

# Old merge_datasets function removed - data is pre-joined via SQL

# Visualization function removed - focusing on data analysis and statistics

def generate_summary_stats(df):
    """Generate summary statistics for the story"""
    print("\n" + "="*60)
    print("KEY FINDINGS FOR YOUR STORY")
    print("="*60)
    
    print(f"Analysis based on {len(df):,} schools with complete data")
    
    # Calculate correlation
    correlation = df['ChronicAbsenteeismRate_clean'].corr(df['FRPM_Rate'])
    print(f"\n📊 CORRELATION: {correlation:.3f}")
    if correlation > 0.5:
        print("→ STRONG positive correlation - poverty strongly predicts absenteeism")
    elif correlation > 0.3:
        print("→ MODERATE positive correlation - poverty is a significant factor")
    
    # High vs low poverty comparison
    high_poverty = df[df['FRPM_Rate'] >= 75]
    low_poverty = df[df['FRPM_Rate'] <= 25]
    
    print(f"\n🏫 POVERTY IMPACT:")
    print(f"High-poverty schools (≥75% FRPM): {len(high_poverty):,} schools")
    print(f"→ Average absenteeism: {high_poverty['ChronicAbsenteeismRate_clean'].mean():.1f}%")
    
    print(f"\nLow-poverty schools (≤25% FRPM): {len(low_poverty):,} schools")
    print(f"→ Average absenteeism: {low_poverty['ChronicAbsenteeismRate_clean'].mean():.1f}%")
    
    gap = high_poverty['ChronicAbsenteeismRate_clean'].mean() - low_poverty['ChronicAbsenteeismRate_clean'].mean()
    print(f"\n💡 EQUITY GAP: {gap:.1f} percentage point difference")
    
    # Worst performing schools
    print(f"\n🚨 SCHOOLS OF CONCERN (Highest Absenteeism):")
    worst_schools = df.nlargest(10, 'ChronicAbsenteeismRate_clean')[
        ['School_Name', 'County_Name', 'ChronicAbsenteeismRate_clean', 'FRPM_Rate']
    ]
    for _, school in worst_schools.iterrows():
        print(f"• {school['School_Name']} ({school['County_Name']}): {school['ChronicAbsenteeismRate_clean']:.1f}% absent, {school['FRPM_Rate']:.1f}% FRPM")
    
    # County analysis
    print(f"\n🌍 COUNTY PATTERNS:")
    county_stats = df.groupby('County_Name').agg({
        'ChronicAbsenteeismRate_clean': 'mean',
        'FRPM_Rate': 'mean',
        'School_Name': 'count'
    }).round(1)
    county_stats.columns = ['Avg_Absenteeism', 'Avg_FRPM', 'School_Count']
    county_stats = county_stats[county_stats['School_Count'] >= 20].sort_values('Avg_Absenteeism', ascending=False)
    
    print("Counties with highest average absenteeism (≥20 schools):")
    for county, stats in county_stats.head(5).iterrows():
        print(f"• {county}: {stats['Avg_Absenteeism']:.1f}% absent, {stats['Avg_FRPM']:.1f}% FRPM ({stats['School_Count']} schools)")
    
    # Charter vs traditional (if column exists)
    if 'Charter_School' in df.columns:
        charter_comparison = df.groupby('Charter_School')['ChronicAbsenteeismRate_clean'].agg(['mean', 'count'])
        print(f"\n🏛️ CHARTER VS TRADITIONAL:")
        for school_type, stats in charter_comparison.iterrows():
            print(f"• {school_type} schools: {stats['mean']:.1f}% average absenteeism ({stats['count']} schools)")

def main():
    """Main analysis pipeline using SQL-cleaned data"""
    print("California Chronic Absenteeism Analysis - Using SQL-Cleaned Data")
    print("="*65)
    
    # Load pre-cleaned and joined dataset
    df_raw = load_data()
    
    # Explore and clean the data
    df_clean = explore_and_clean_data(df_raw)
    
    # Generate summary statistics for your story
    generate_summary_stats(df_clean)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("✅ Your SQL approach made this analysis much more efficient!")
    print("✅ Use the statistical insights above for your data journalism story.")
    print("✅ The data is ready for further analysis or export to other tools.")
    
    return df_clean

if __name__ == "__main__":
    clean_data = main()
