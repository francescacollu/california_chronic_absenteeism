"""
Extreme Poverty Impact Analysis
Analyzing chronic absenteeism in California schools where poverty reaches 90%+
Focus: Systemic challenges and resource needs in highest-poverty schools
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

def load_and_prepare_data():
    """Load and prepare the absenteeism data with poverty indicators"""
    print("Loading data...")
    
    # Load the main dataset
    df = pd.read_csv('data/tot_absenteeism_with_poverty.csv')
    
    # Clean and prepare data - handle non-numeric values
    # Convert ChronicAbsenteeismRate to numeric, coercing errors to NaN
    df['ChronicAbsenteeismRate'] = pd.to_numeric(df['ChronicAbsenteeismRate'], errors='coerce')
    
    # Convert percentage strings to floats if needed
    if df['Percent_Eligible_FRPM_K_12'].dtype == 'object':
        df['Percent_Eligible_FRPM_K_12'] = df['Percent_Eligible_FRPM_K_12'].str.rstrip('%').astype(float)
    
    # Drop rows with missing critical data
    df = df.dropna(subset=['ChronicAbsenteeismRate', 'Percent_Eligible_FRPM_K_12'])
    
    print(f"Total schools in dataset: {len(df)}")
    
    return df

def identify_extreme_poverty_schools(df, poverty_threshold=90):
    """Identify schools with extreme poverty rates (90%+)"""
    extreme_poverty = df[df['Percent_Eligible_FRPM_K_12'] >= poverty_threshold].copy()
    
    print(f"Schools with {poverty_threshold}%+ poverty: {len(extreme_poverty)}")
    print(f"Percentage of all schools: {len(extreme_poverty)/len(df)*100:.1f}%")
    
    return extreme_poverty

def analyze_extreme_poverty_patterns(df, extreme_poverty):
    """Analyze absenteeism patterns in extreme poverty schools"""
    print("\n=== EXTREME POVERTY ANALYSIS ===")
    
    # Basic statistics
    print(f"\nExtreme Poverty Schools (90%+ FRPM):")
    print(f"Count: {len(extreme_poverty)}")
    print(f"Average Absenteeism Rate: {extreme_poverty['ChronicAbsenteeismRate'].mean():.1f}%")
    print(f"Median Absenteeism Rate: {extreme_poverty['ChronicAbsenteeismRate'].median():.1f}%")
    print(f"Max Absenteeism Rate: {extreme_poverty['ChronicAbsenteeismRate'].max():.1f}%")
    
    # Compare with all schools
    print(f"\nComparison with All Schools:")
    print(f"All Schools Average: {df['ChronicAbsenteeismRate'].mean():.1f}%")
    print(f"Difference: +{extreme_poverty['ChronicAbsenteeismRate'].mean() - df['ChronicAbsenteeismRate'].mean():.1f} percentage points")
    
    # Poverty level distribution in extreme poverty schools
    print(f"\nPoverty Distribution in Extreme Poverty Schools:")
    print(f"90-95%: {len(extreme_poverty[(extreme_poverty['Percent_Eligible_FRPM_K_12'] >= 90) & (extreme_poverty['Percent_Eligible_FRPM_K_12'] < 95)])}")
    print(f"95-99%: {len(extreme_poverty[(extreme_poverty['Percent_Eligible_FRPM_K_12'] >= 95) & (extreme_poverty['Percent_Eligible_FRPM_K_12'] < 99)])}")
    print(f"99-100%: {len(extreme_poverty[extreme_poverty['Percent_Eligible_FRPM_K_12'] >= 99])}")
    
    return extreme_poverty

def analyze_by_school_characteristics(extreme_poverty):
    """Analyze extreme poverty schools by various characteristics"""
    print("\n=== SCHOOL CHARACTERISTICS ANALYSIS ===")
    
    # By Charter vs Traditional
    if 'Charter_School' in extreme_poverty.columns:
        charter_analysis = extreme_poverty.groupby('Charter_School').agg({
            'ChronicAbsenteeismRate': ['count', 'mean', 'median'],
            'Percent_Eligible_FRPM_K_12': 'mean'
        }).round(1)
        print("\nBy Charter Status:")
        print(charter_analysis)
    
    # By School Type
    if 'School_Type' in extreme_poverty.columns:
        school_type_analysis = extreme_poverty.groupby('School_Type').agg({
            'ChronicAbsenteeismRate': ['count', 'mean', 'median'],
            'Percent_Eligible_FRPM_K_12': 'mean'
        }).round(1)
        print("\nBy School Type:")
        print(school_type_analysis)
    
    # By County (top 10)
    county_analysis = extreme_poverty.groupby('County_Name').agg({
        'ChronicAbsenteeismRate': ['count', 'mean'],
        'Percent_Eligible_FRPM_K_12': 'mean'
    }).round(1)
    county_analysis.columns = ['School_Count', 'Avg_Absenteeism', 'Avg_Poverty']
    county_analysis = county_analysis.sort_values('School_Count', ascending=False)
    print("\nTop 10 Counties by Number of Extreme Poverty Schools:")
    print(county_analysis.head(10))
    
    return county_analysis

def create_extreme_poverty_visualizations(df, extreme_poverty):
    """Create visualizations for extreme poverty analysis"""
    print("\nCreating visualizations...")
    
    # Create output directory
    os.makedirs('visualizations/extreme_poverty', exist_ok=True)
    
    # 1. Distribution comparison
    fig1 = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            'Absenteeism Rate Distribution',
            'Poverty Rate Distribution', 
            'Absenteeism vs Poverty (Extreme Poverty Schools)',
            'School Count by Poverty Level'
        ],
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Absenteeism distribution comparison
    fig1.add_trace(
        go.Histogram(x=df['ChronicAbsenteeismRate'], name='All Schools', 
                    opacity=0.7, nbinsx=30, marker_color='lightblue'),
        row=1, col=1
    )
    fig1.add_trace(
        go.Histogram(x=extreme_poverty['ChronicAbsenteeismRate'], name='90%+ Poverty', 
                    opacity=0.7, nbinsx=30, marker_color='red'),
        row=1, col=1
    )
    
    # Poverty distribution in extreme poverty schools
    fig1.add_trace(
        go.Histogram(x=extreme_poverty['Percent_Eligible_FRPM_K_12'], name='Poverty Distribution', 
                    nbinsx=20, marker_color='orange'),
        row=1, col=2
    )
    
    # Scatter plot for extreme poverty schools
    fig1.add_trace(
        go.Scatter(x=extreme_poverty['Percent_Eligible_FRPM_K_12'], 
                  y=extreme_poverty['ChronicAbsenteeismRate'],
                  mode='markers', name='90%+ Poverty Schools',
                  marker=dict(color='red', size=6, opacity=0.6)),
        row=2, col=1
    )
    
    # School count by poverty bins
    poverty_bins = pd.cut(extreme_poverty['Percent_Eligible_FRPM_K_12'], 
                         bins=[90, 92, 94, 96, 98, 100], 
                         labels=['90-92%', '92-94%', '94-96%', '96-98%', '98-100%'])
    bin_counts = poverty_bins.value_counts().sort_index()
    
    fig1.add_trace(
        go.Bar(x=bin_counts.index, y=bin_counts.values, 
               name='School Count', marker_color='purple'),
        row=2, col=2
    )
    
    fig1.update_layout(
        title_text="Extreme Poverty Schools Analysis - Overview",
        height=800,
        showlegend=True
    )
    
    fig1.update_xaxes(title_text="Chronic Absenteeism Rate (%)", row=1, col=1)
    fig1.update_xaxes(title_text="Poverty Rate (%)", row=1, col=2)
    fig1.update_xaxes(title_text="Poverty Rate (%)", row=2, col=1)
    fig1.update_xaxes(title_text="Poverty Range", row=2, col=2)
    
    fig1.update_yaxes(title_text="Number of Schools", row=1, col=1)
    fig1.update_yaxes(title_text="Number of Schools", row=1, col=2)
    fig1.update_yaxes(title_text="Absenteeism Rate (%)", row=2, col=1)
    fig1.update_yaxes(title_text="Number of Schools", row=2, col=2)
    
    fig1.write_html('visualizations/extreme_poverty/extreme_poverty_overview.html')
    
    # 2. County analysis
    county_data = extreme_poverty.groupby('County_Name').agg({
        'ChronicAbsenteeismRate': 'mean',
        'Percent_Eligible_FRPM_K_12': 'mean',
        'School_Name': 'count'
    }).round(1)
    county_data.columns = ['Avg_Absenteeism', 'Avg_Poverty', 'School_Count']
    county_data = county_data[county_data['School_Count'] >= 5].sort_values('Avg_Absenteeism', ascending=False)
    
    fig2 = px.scatter(
        county_data.reset_index(), 
        x='Avg_Poverty', 
        y='Avg_Absenteeism',
        size='School_Count',
        hover_name='County_Name',
        title='Average Absenteeism vs Poverty by County (Extreme Poverty Schools Only)',
        labels={
            'Avg_Poverty': 'Average Poverty Rate (%)',
            'Avg_Absenteeism': 'Average Absenteeism Rate (%)',
            'School_Count': 'Number of Schools'
        }
    )
    fig2.write_html('visualizations/extreme_poverty/county_extreme_poverty_analysis.html')
    
    # 3. School type comparison
    if 'School_Type' in extreme_poverty.columns:
        school_type_data = extreme_poverty.groupby('School_Type').agg({
            'ChronicAbsenteeismRate': ['mean', 'count'],
            'Percent_Eligible_FRPM_K_12': 'mean'
        }).round(1)
        school_type_data.columns = ['Avg_Absenteeism', 'School_Count', 'Avg_Poverty']
        school_type_data = school_type_data[school_type_data['School_Count'] >= 10]
        
        fig3 = px.bar(
            school_type_data.reset_index(),
            x='School_Type',
            y='Avg_Absenteeism',
            title='Average Absenteeism Rate by School Type (90%+ Poverty Schools)',
            labels={
                'School_Type': 'School Type',
                'Avg_Absenteeism': 'Average Absenteeism Rate (%)'
            }
        )
        fig3.update_xaxes(tickangle=45)
        fig3.write_html('visualizations/extreme_poverty/school_type_comparison.html')
    
    # 4. Severity analysis - schools with both high poverty AND high absenteeism
    severe_cases = extreme_poverty[extreme_poverty['ChronicAbsenteeismRate'] >= 50].copy()
    
    fig4 = px.scatter(
        extreme_poverty,
        x='Percent_Eligible_FRPM_K_12',
        y='ChronicAbsenteeismRate',
        color=extreme_poverty['ChronicAbsenteeismRate'] >= 50,
        title='Extreme Poverty Schools: Identifying Severe Cases (50%+ Absenteeism)',
        labels={
            'Percent_Eligible_FRPM_K_12': 'Poverty Rate (%)',
            'ChronicAbsenteeismRate': 'Chronic Absenteeism Rate (%)',
            'color': 'Severe Case (50%+ Absent)'
        },
        color_discrete_map={True: 'red', False: 'blue'}
    )
    fig4.add_hline(y=50, line_dash="dash", line_color="red", 
                   annotation_text="50% Absenteeism Threshold")
    fig4.write_html('visualizations/extreme_poverty/severe_cases_analysis.html')
    
    print(f"Severe cases (90%+ poverty AND 50%+ absenteeism): {len(severe_cases)}")
    
    return severe_cases

def generate_insights_report(df, extreme_poverty, severe_cases):
    """Generate a comprehensive insights report"""
    print("\n=== INSIGHTS REPORT ===")
    
    total_schools = len(df)
    extreme_count = len(extreme_poverty)
    severe_count = len(severe_cases)
    
    print(f"\n📊 KEY STATISTICS:")
    print(f"• Total schools analyzed: {total_schools:,}")
    print(f"• Schools with 90%+ poverty: {extreme_count:,} ({extreme_count/total_schools*100:.1f}%)")
    print(f"• Severe cases (90%+ poverty + 50%+ absenteeism): {severe_count:,} ({severe_count/total_schools*100:.2f}%)")
    
    print(f"\n📈 ABSENTEEISM IMPACT:")
    avg_all = df['ChronicAbsenteeismRate'].mean()
    avg_extreme = extreme_poverty['ChronicAbsenteeismRate'].mean()
    print(f"• Average absenteeism (all schools): {avg_all:.1f}%")
    print(f"• Average absenteeism (90%+ poverty): {avg_extreme:.1f}%")
    print(f"• Impact of extreme poverty: +{avg_extreme - avg_all:.1f} percentage points")
    
    print(f"\n🏫 SCHOOL CHARACTERISTICS:")
    if 'Charter_School' in extreme_poverty.columns:
        charter_pct = (extreme_poverty['Charter_School'] == 'Yes').mean() * 100
        print(f"• Charter schools among extreme poverty: {charter_pct:.1f}%")
    
    # Top counties
    top_counties = extreme_poverty['County_Name'].value_counts().head(5)
    print(f"\n🌍 TOP COUNTIES (by number of extreme poverty schools):")
    for county, count in top_counties.items():
        print(f"• {county}: {count} schools")
    
    print(f"\n⚠️  SYSTEMIC CHALLENGES IDENTIFIED:")
    print(f"• {severe_count} schools face dual crisis (extreme poverty + severe absenteeism)")
    print(f"• Average poverty rate in severe cases: {severe_cases['Percent_Eligible_FRPM_K_12'].mean():.1f}%")
    print(f"• Average absenteeism in severe cases: {severe_cases['ChronicAbsenteeismRate'].mean():.1f}%")
    
    return {
        'total_schools': total_schools,
        'extreme_poverty_count': extreme_count,
        'severe_cases_count': severe_count,
        'avg_absenteeism_all': avg_all,
        'avg_absenteeism_extreme': avg_extreme,
        'impact': avg_extreme - avg_all
    }

def main():
    """Main analysis function"""
    print("🔍 EXTREME POVERTY IMPACT ANALYSIS")
    print("=" * 50)
    
    # Load data
    df = load_and_prepare_data()
    
    # Identify extreme poverty schools
    extreme_poverty = identify_extreme_poverty_schools(df, poverty_threshold=90)
    
    # Analyze patterns
    extreme_poverty = analyze_extreme_poverty_patterns(df, extreme_poverty)
    
    # Analyze by characteristics
    county_analysis = analyze_by_school_characteristics(extreme_poverty)
    
    # Create visualizations
    severe_cases = create_extreme_poverty_visualizations(df, extreme_poverty)
    
    # Generate insights
    insights = generate_insights_report(df, extreme_poverty, severe_cases)
    
    print(f"\n✅ Analysis complete! Check visualizations/extreme_poverty/ folder")
    print(f"📊 Key finding: Extreme poverty increases absenteeism by {insights['impact']:.1f} percentage points")

if __name__ == "__main__":
    main()
