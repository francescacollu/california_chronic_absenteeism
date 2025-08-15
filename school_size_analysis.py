#!/usr/bin/env python3
"""
School Size Impact on Chronic Absenteeism Analysis
Explores how school enrollment size affects attendance patterns
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

def load_and_prepare_data():
    """Load and clean the dataset for school size analysis"""
    print("Loading data for school size analysis...")
    
    # Load the merged dataset
    df = pd.read_csv('data/tot_absenteeism_with_poverty.csv')
    print(f"Loaded dataset: {df.shape[0]:,} rows")
    
    # Clean chronic absenteeism rate (handle asterisks)
    df['ChronicAbsenteeismRate_clean'] = pd.to_numeric(
        df['ChronicAbsenteeismRate'].replace('*', None), 
        errors='coerce'
    )
    
    # Clean FRPM percentage
    df['FRPM_Rate'] = df['Percent_Eligible_FRPM_K_12'].str.replace('%', '').astype(float)
    
    # Clean enrollment data - use Enrollment_K_12 as primary enrollment metric
    df['Enrollment_clean'] = pd.to_numeric(df['Enrollment_K_12'], errors='coerce')
    
    # Remove schools with missing critical data
    df_clean = df.dropna(subset=['ChronicAbsenteeismRate_clean', 'FRPM_Rate', 'Enrollment_clean']).copy()
    
    # Filter out extreme outliers (enrollment > 5000 or < 10)
    df_clean = df_clean[(df_clean['Enrollment_clean'] >= 10) & (df_clean['Enrollment_clean'] <= 5000)].copy()
    
    print(f"Schools with complete data: {len(df_clean):,}")
    print(f"Enrollment range: {df_clean['Enrollment_clean'].min():.0f} to {df_clean['Enrollment_clean'].max():.0f}")
    
    return df_clean

def categorize_school_size(df):
    """Categorize schools by enrollment size"""
    print("\nCategorizing schools by size...")
    
    # Define size categories
    def get_size_category(enrollment):
        if enrollment < 200:
            return 'Small (<200)'
        elif enrollment <= 800:
            return 'Medium (200-800)'
        else:
            return 'Large (>800)'
    
    df['Size_Category'] = df['Enrollment_clean'].apply(get_size_category)
    
    # Show distribution
    size_dist = df['Size_Category'].value_counts().sort_index()
    print("\nSchool size distribution:")
    for category, count in size_dist.items():
        pct = count / len(df) * 100
        print(f"• {category}: {count:,} schools ({pct:.1f}%)")
    
    return df

def analyze_size_impact(df):
    """Analyze how school size impacts chronic absenteeism"""
    print("\n" + "="*60)
    print("SCHOOL SIZE IMPACT ANALYSIS")
    print("="*60)
    
    # Calculate statistics by size category
    size_stats = df.groupby('Size_Category').agg({
        'ChronicAbsenteeismRate_clean': ['mean', 'median', 'std', 'count'],
        'FRPM_Rate': 'mean',
        'Enrollment_clean': ['mean', 'min', 'max']
    }).round(2)
    
    # Flatten column names
    size_stats.columns = ['_'.join(col).strip() for col in size_stats.columns]
    
    print("\nAbsenteeism by School Size:")
    print("-" * 40)
    
    for category in ['Small (<200)', 'Medium (200-800)', 'Large (>800)']:
        if category in size_stats.index:
            stats = size_stats.loc[category]
            print(f"\n{category} Schools:")
            print(f"  • Count: {stats['ChronicAbsenteeismRate_clean_count']:.0f} schools")
            print(f"  • Average absenteeism: {stats['ChronicAbsenteeismRate_clean_mean']:.1f}%")
            print(f"  • Median absenteeism: {stats['ChronicAbsenteeismRate_clean_median']:.1f}%")
            print(f"  • Average enrollment: {stats['Enrollment_clean_mean']:.0f}")
            print(f"  • Average poverty rate: {stats['FRPM_Rate_mean']:.1f}%")
    
    return size_stats

def analyze_rural_urban_patterns(df):
    """Analyze rural vs urban patterns by school size"""
    print("\n" + "="*60)
    print("RURAL VS URBAN PATTERNS BY SIZE")
    print("="*60)
    
    # Create a proxy for rural/urban based on county population patterns
    # Small schools in certain counties are likely rural
    county_school_density = df.groupby('County_Name').agg({
        'School_Name': 'count',
        'Enrollment_clean': 'mean'
    })
    
    # Counties with fewer schools and smaller average enrollment are likely more rural
    rural_counties = county_school_density[
        (county_school_density['School_Name'] < 50) & 
        (county_school_density['Enrollment_clean'] < 400)
    ].index.tolist()
    
    df['Rural_Proxy'] = df['County_Name'].isin(rural_counties)
    df['Area_Type'] = df['Rural_Proxy'].map({True: 'Rural-like', False: 'Urban-like'})
    
    # Analyze patterns
    rural_urban_stats = df.groupby(['Size_Category', 'Area_Type']).agg({
        'ChronicAbsenteeismRate_clean': 'mean',
        'FRPM_Rate': 'mean',
        'School_Name': 'count'
    }).round(1)
    
    print("\nAbsenteeism by Size and Area Type:")
    print("-" * 45)
    
    for size in ['Small (<200)', 'Medium (200-800)', 'Large (>800)']:
        print(f"\n{size}:")
        for area in ['Rural-like', 'Urban-like']:
            try:
                stats = rural_urban_stats.loc[(size, area)]
                print(f"  {area}: {stats['ChronicAbsenteeismRate_clean']:.1f}% absenteeism, "
                      f"{stats['FRPM_Rate']:.1f}% poverty ({stats['School_Name']} schools)")
            except KeyError:
                continue
    
    return df

def create_size_visualizations(df):
    """Create visualizations for school size analysis"""
    print("\nCreating school size visualizations...")
    
    # Create output directory
    os.makedirs('visualizations', exist_ok=True)
    
    # 1. Box plot: Absenteeism by school size
    fig1 = px.box(
        df, 
        x='Size_Category', 
        y='ChronicAbsenteeismRate_clean',
        title='Chronic Absenteeism Rates by School Size',
        labels={
            'Size_Category': 'School Size Category',
            'ChronicAbsenteeismRate_clean': 'Chronic Absenteeism Rate (%)'
        },
        color='Size_Category',
        color_discrete_sequence=['#FF6B6B', '#4ECDC4', '#45B7D1']
    )
    
    fig1.update_layout(
        showlegend=False,
        height=500,
        title_x=0.5
    )
    
    # 2. Scatter plot: Enrollment vs Absenteeism with size categories
    fig2 = px.scatter(
        df.sample(n=min(2000, len(df))),  # Sample for performance
        x='Enrollment_clean',
        y='ChronicAbsenteeismRate_clean',
        color='Size_Category',
        title='School Enrollment vs Chronic Absenteeism Rate',
        labels={
            'Enrollment_clean': 'School Enrollment (K-12)',
            'ChronicAbsenteeismRate_clean': 'Chronic Absenteeism Rate (%)'
        },
        opacity=0.6,
        color_discrete_sequence=['#FF6B6B', '#4ECDC4', '#45B7D1']
    )
    
    fig2.update_layout(height=500, title_x=0.5)
    
    # 3. Bar chart: Average absenteeism by size category
    size_means = df.groupby('Size_Category')['ChronicAbsenteeismRate_clean'].mean().reset_index()
    
    fig3 = px.bar(
        size_means,
        x='Size_Category',
        y='ChronicAbsenteeismRate_clean',
        title='Average Chronic Absenteeism Rate by School Size',
        labels={
            'Size_Category': 'School Size Category',
            'ChronicAbsenteeismRate_clean': 'Average Chronic Absenteeism Rate (%)'
        },
        color='Size_Category',
        color_discrete_sequence=['#FF6B6B', '#4ECDC4', '#45B7D1']
    )
    
    fig3.update_layout(
        showlegend=False,
        height=500,
        title_x=0.5
    )
    
    # Add value labels on bars
    fig3.update_traces(texttemplate='%{y:.1f}%', textposition='outside')
    
    # Save visualizations
    fig1.write_html('visualizations/school_size/absenteeism_by_school_size_boxplot.html')
    fig2.write_html('visualizations/school_size/enrollment_vs_absenteeism_scatter.html')
    fig3.write_html('visualizations/school_size/average_absenteeism_by_size.html')
    
    print("✅ Visualizations saved to visualizations/ folder")
    
    return fig1, fig2, fig3

def generate_story_insights(df, size_stats):
    """Generate key insights for the story"""
    print("\n" + "="*60)
    print("KEY STORY INSIGHTS: SCHOOL SIZE IMPACT")
    print("="*60)
    
    # Calculate key metrics
    small_avg = size_stats.loc['Small (<200)', 'ChronicAbsenteeismRate_clean_mean']
    medium_avg = size_stats.loc['Medium (200-800)', 'ChronicAbsenteeismRate_clean_mean']
    large_avg = size_stats.loc['Large (>800)', 'ChronicAbsenteeismRate_clean_mean']
    
    small_count = size_stats.loc['Small (<200)', 'ChronicAbsenteeismRate_clean_count']
    medium_count = size_stats.loc['Medium (200-800)', 'ChronicAbsenteeismRate_clean_count']
    large_count = size_stats.loc['Large (>800)', 'ChronicAbsenteeismRate_clean_count']
    
    print(f"\n📊 HEADLINE FINDINGS:")
    print(f"• Small schools (<200): {small_avg:.1f}% average absenteeism ({small_count:.0f} schools)")
    print(f"• Medium schools (200-800): {medium_avg:.1f}% average absenteeism ({medium_count:.0f} schools)")
    print(f"• Large schools (>800): {large_avg:.1f}% average absenteeism ({large_count:.0f} schools)")
    
    # Find the pattern
    if small_avg > medium_avg and small_avg > large_avg:
        print(f"\n💡 KEY INSIGHT: Small schools have the HIGHEST absenteeism rates")
        gap = small_avg - min(medium_avg, large_avg)
        print(f"   → {gap:.1f} percentage point gap between small and best-performing size")
    elif large_avg > medium_avg and large_avg > small_avg:
        print(f"\n💡 KEY INSIGHT: Large schools have the HIGHEST absenteeism rates")
        gap = large_avg - min(medium_avg, small_avg)
        print(f"   → {gap:.1f} percentage point gap between large and best-performing size")
    else:
        print(f"\n💡 KEY INSIGHT: Medium-sized schools perform best")
    
    # Correlation analysis
    correlation = df['Enrollment_clean'].corr(df['ChronicAbsenteeismRate_clean'])
    print(f"\n📈 ENROLLMENT-ABSENTEEISM CORRELATION: {correlation:.3f}")
    
    if abs(correlation) > 0.1:
        direction = "positive" if correlation > 0 else "negative"
        strength = "strong" if abs(correlation) > 0.3 else "moderate" if abs(correlation) > 0.1 else "weak"
        print(f"   → {strength.title()} {direction} correlation")
    else:
        print("   → Very weak correlation - size may not be the primary factor")
    
    # Rural vs Urban insights (if available)
    if 'Area_Type' in df.columns:
        rural_small = df[(df['Size_Category'] == 'Small (<200)') & (df['Area_Type'] == 'Rural-like')]
        urban_small = df[(df['Size_Category'] == 'Small (<200)') & (df['Area_Type'] == 'Urban-like')]
        
        if len(rural_small) > 10 and len(urban_small) > 10:
            rural_avg = rural_small['ChronicAbsenteeismRate_clean'].mean()
            urban_avg = urban_small['ChronicAbsenteeismRate_clean'].mean()
            
            print(f"\n🌾 RURAL VS URBAN SMALL SCHOOLS:")
            print(f"• Rural-like small schools: {rural_avg:.1f}% absenteeism")
            print(f"• Urban-like small schools: {urban_avg:.1f}% absenteeism")
            
            if abs(rural_avg - urban_avg) > 2:
                better = "Rural-like" if rural_avg < urban_avg else "Urban-like"
                gap = abs(rural_avg - urban_avg)
                print(f"   → {better} small schools perform {gap:.1f} points better")

def main():
    """Main analysis pipeline for school size impact"""
    print("California School Size Impact Analysis")
    print("="*50)
    
    # Load and prepare data
    df = load_and_prepare_data()
    
    # Categorize by school size
    df = categorize_school_size(df)
    
    # Analyze size impact
    size_stats = analyze_size_impact(df)
    
    # Analyze rural vs urban patterns
    df = analyze_rural_urban_patterns(df)
    
    # Create visualizations
    create_size_visualizations(df)
    
    # Generate story insights
    generate_story_insights(df, size_stats)
    
    print("\n" + "="*60)
    print("SCHOOL SIZE ANALYSIS COMPLETE!")
    print("="*60)
    print("✅ Check visualizations/ folder for interactive charts")
    print("✅ Use insights above for your data journalism story")
    
    return df, size_stats

if __name__ == "__main__":
    data, stats = main()
