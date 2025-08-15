#!/usr/bin/env python3

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt

def load_and_clean_data():
    """Load and clean the merged dataset for charter vs traditional analysis"""
    print("Loading merged dataset...")
    
    # Load the pre-joined dataset
    df = pd.read_csv('data/tot_absenteeism_with_poverty.csv')
    print(f"Original dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
    
    # Clean the data
    print("\nCleaning data...")
    
    # Convert chronic absenteeism rate (handle asterisks and missing values)
    df['ChronicAbsenteeismRate_clean'] = pd.to_numeric(
        df['ChronicAbsenteeismRate'].replace('*', None), 
        errors='coerce'
    )
    
    # Convert FRPM percentage  
    df['FRPM_Rate'] = df['Percent_Eligible_FRPM_K_12'].str.replace('%', '').astype(float)
    
    # Filter for school-level data only (Aggregate_Level = 'S')
    df = df[df['Aggregate_Level'] == 'S'].copy()
    
    # Filter for 'TA' (Total All) reporting category to avoid double counting
    df = df[df['Reporting_Category'] == 'TA'].copy()
    
    # Remove schools with missing data
    df_clean = df.dropna(subset=['ChronicAbsenteeismRate_clean', 'FRPM_Rate', 'Charter_School']).copy()
    
    # Create poverty level categories
    df_clean['Poverty_Level'] = pd.cut(
        df_clean['FRPM_Rate'], 
        bins=[0, 25, 50, 75, 100], 
        labels=['Low (0-25%)', 'Medium-Low (25-50%)', 'Medium-High (50-75%)', 'High (75-100%)'],
        include_lowest=True
    )
    
    print(f"Schools with complete data: {len(df_clean):,}")
    print(f"Charter schools: {len(df_clean[df_clean['Charter_School'] == 'Yes']):,}")
    print(f"Traditional schools: {len(df_clean[df_clean['Charter_School'] == 'No']):,}")
    
    return df_clean

def basic_comparison_analysis(df):
    """Basic comparison between charter and traditional schools"""
    print("\n" + "="*80)
    print("CHARTER VS TRADITIONAL SCHOOLS: BASIC COMPARISON")
    print("="*80)
    
    # Overall comparison
    charter_schools = df[df['Charter_School'] == 'Yes']
    traditional_schools = df[df['Charter_School'] == 'No']
    
    print(f"\n📊 OVERALL COMPARISON:")
    print(f"Charter Schools ({len(charter_schools):,} schools):")
    print(f"  → Average absenteeism: {charter_schools['ChronicAbsenteeismRate_clean'].mean():.1f}%")
    print(f"  → Median absenteeism: {charter_schools['ChronicAbsenteeismRate_clean'].median():.1f}%")
    print(f"  → Average poverty rate: {charter_schools['FRPM_Rate'].mean():.1f}%")
    
    print(f"\nTraditional Schools ({len(traditional_schools):,} schools):")
    print(f"  → Average absenteeism: {traditional_schools['ChronicAbsenteeismRate_clean'].mean():.1f}%")
    print(f"  → Median absenteeism: {traditional_schools['ChronicAbsenteeismRate_clean'].median():.1f}%")
    print(f"  → Average poverty rate: {traditional_schools['FRPM_Rate'].mean():.1f}%")
    
    # Statistical test
    t_stat, p_value = stats.ttest_ind(
        charter_schools['ChronicAbsenteeismRate_clean'].dropna(),
        traditional_schools['ChronicAbsenteeismRate_clean'].dropna()
    )
    
    print(f"\n📈 STATISTICAL SIGNIFICANCE:")
    print(f"T-test p-value: {p_value:.6f}")
    if p_value < 0.001:
        print("✅ Highly significant difference (p < 0.001)")
    elif p_value < 0.05:
        print("✅ Significant difference (p < 0.05)")
    else:
        print("❌ No significant difference (p ≥ 0.05)")

def poverty_controlled_analysis(df):
    """Analyze charter vs traditional controlling for poverty levels"""
    print("\n" + "="*80)
    print("CHARTER VS TRADITIONAL: CONTROLLING FOR POVERTY LEVELS")
    print("="*80)
    
    # Analysis by poverty level
    poverty_analysis = []
    
    for poverty_level in df['Poverty_Level'].cat.categories:
        subset = df[df['Poverty_Level'] == poverty_level]
        charter_subset = subset[subset['Charter_School'] == 'Yes']
        traditional_subset = subset[subset['Charter_School'] == 'No']
        
        if len(charter_subset) > 0 and len(traditional_subset) > 0:
            # Statistical test
            t_stat, p_value = stats.ttest_ind(
                charter_subset['ChronicAbsenteeismRate_clean'].dropna(),
                traditional_subset['ChronicAbsenteeismRate_clean'].dropna()
            )
            
            analysis_row = {
                'Poverty_Level': poverty_level,
                'Charter_Count': len(charter_subset),
                'Traditional_Count': len(traditional_subset),
                'Charter_Avg_Absenteeism': charter_subset['ChronicAbsenteeismRate_clean'].mean(),
                'Traditional_Avg_Absenteeism': traditional_subset['ChronicAbsenteeismRate_clean'].mean(),
                'Difference': charter_subset['ChronicAbsenteeismRate_clean'].mean() - traditional_subset['ChronicAbsenteeismRate_clean'].mean(),
                'P_Value': p_value,
                'Significant': p_value < 0.05
            }
            poverty_analysis.append(analysis_row)
    
    poverty_df = pd.DataFrame(poverty_analysis)
    
    print(f"\n🎯 POVERTY-CONTROLLED COMPARISON:")
    for _, row in poverty_df.iterrows():
        print(f"\n{row['Poverty_Level']} FRPM Schools:")
        print(f"  Charter ({row['Charter_Count']:,} schools): {row['Charter_Avg_Absenteeism']:.1f}% avg absenteeism")
        print(f"  Traditional ({row['Traditional_Count']:,} schools): {row['Traditional_Avg_Absenteeism']:.1f}% avg absenteeism")
        print(f"  → Difference: {row['Difference']:+.1f} percentage points")
        
        if row['Significant']:
            if row['Difference'] > 0:
                print(f"  ✅ Charter schools have SIGNIFICANTLY HIGHER absenteeism (p={row['P_Value']:.4f})")
            else:
                print(f"  ✅ Charter schools have SIGNIFICANTLY LOWER absenteeism (p={row['P_Value']:.4f})")
        else:
            print(f"  ❌ No significant difference (p={row['P_Value']:.4f})")
    
    return poverty_df

def create_visualizations(df, poverty_df):
    """Create comprehensive visualizations for charter vs traditional analysis"""
    print("\n" + "="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    
    # 1. Overall comparison boxplot
    fig1 = px.box(
        df, 
        x='Charter_School', 
        y='ChronicAbsenteeismRate_clean',
        title='Chronic Absenteeism: Charter vs Traditional Schools',
        labels={
            'Charter_School': 'School Type',
            'ChronicAbsenteeismRate_clean': 'Chronic Absenteeism Rate (%)'
        },
        color='Charter_School',
        color_discrete_map={'Yes': '#E74C3C', 'No': '#3498DB'}
    )
    
    fig1.update_layout(
        showlegend=False,
        height=500,
        title_x=0.5
    )
    
    fig1.update_xaxes(tickvals=['Yes', 'No'], ticktext=['Charter Schools', 'Traditional Schools'])
    
    fig1.write_html('visualizations/charter_vs_traditional/charter_vs_traditional_boxplot.html')
    print("✅ Created: charter_vs_traditional_boxplot.html")
    
    # 2. Poverty-controlled comparison
    fig2 = go.Figure()
    
    # Add charter schools
    fig2.add_trace(go.Bar(
        name='Charter Schools',
        x=poverty_df['Poverty_Level'],
        y=poverty_df['Charter_Avg_Absenteeism'],
        marker_color='#E74C3C',
        text=[f"{val:.1f}%" for val in poverty_df['Charter_Avg_Absenteeism']],
        textposition='outside'
    ))
    
    # Add traditional schools
    fig2.add_trace(go.Bar(
        name='Traditional Schools',
        x=poverty_df['Poverty_Level'],
        y=poverty_df['Traditional_Avg_Absenteeism'],
        marker_color='#3498DB',
        text=[f"{val:.1f}%" for val in poverty_df['Traditional_Avg_Absenteeism']],
        textposition='outside'
    ))
    
    fig2.update_layout(
        title='Charter vs Traditional Schools: Absenteeism by Poverty Level',
        xaxis_title='Poverty Level (% Eligible for Free/Reduced Price Meals)',
        yaxis_title='Average Chronic Absenteeism Rate (%)',
        barmode='group',
        height=600,
        title_x=0.5
    )
    
    fig2.write_html('visualizations/charter_vs_traditional/charter_vs_traditional_by_poverty.html')
    print("✅ Created: charter_vs_traditional_by_poverty.html")
    
    # 3. Scatter plot with poverty control
    fig3 = px.scatter(
        df,
        x='FRPM_Rate',
        y='ChronicAbsenteeismRate_clean',
        color='Charter_School',
        title='Absenteeism vs Poverty: Charter vs Traditional Schools',
        labels={
            'FRPM_Rate': 'Poverty Rate (% Eligible for Free/Reduced Price Meals)',
            'ChronicAbsenteeismRate_clean': 'Chronic Absenteeism Rate (%)',
            'Charter_School': 'School Type'
        },
        color_discrete_map={'Yes': '#E74C3C', 'No': '#3498DB'},
        opacity=0.6,
        hover_data=['School_Name', 'County_Name']
    )
    
    # Add trend lines
    charter_data = df[df['Charter_School'] == 'Yes']
    traditional_data = df[df['Charter_School'] == 'No']
    
    # Charter trend line
    z_charter = np.polyfit(charter_data['FRPM_Rate'], charter_data['ChronicAbsenteeismRate_clean'], 1)
    p_charter = np.poly1d(z_charter)
    fig3.add_trace(go.Scatter(
        x=charter_data['FRPM_Rate'].sort_values(),
        y=p_charter(charter_data['FRPM_Rate'].sort_values()),
        mode='lines',
        name='Charter Trend',
        line=dict(color='#E74C3C', width=3, dash='dash')
    ))
    
    # Traditional trend line
    z_traditional = np.polyfit(traditional_data['FRPM_Rate'], traditional_data['ChronicAbsenteeismRate_clean'], 1)
    p_traditional = np.poly1d(z_traditional)
    fig3.add_trace(go.Scatter(
        x=traditional_data['FRPM_Rate'].sort_values(),
        y=p_traditional(traditional_data['FRPM_Rate'].sort_values()),
        mode='lines',
        name='Traditional Trend',
        line=dict(color='#3498DB', width=3, dash='dash')
    ))
    
    fig3.update_layout(height=600, title_x=0.5)
    fig3.write_html('visualizations//charter_vs_traditional/charter_vs_traditional_scatter.html')
    print("✅ Created: charter_vs_traditional_scatter.html")
    
    # 4. County-level analysis
    county_analysis = df.groupby(['County_Name', 'Charter_School']).agg({
        'ChronicAbsenteeismRate_clean': 'mean',
        'FRPM_Rate': 'mean',
        'School_Name': 'count'
    }).round(1)
    
    county_analysis.columns = ['Avg_Absenteeism', 'Avg_FRPM', 'School_Count']
    county_analysis = county_analysis.reset_index()
    
    # Filter for counties with both charter and traditional schools (≥5 each)
    counties_with_both = []
    for county in county_analysis['County_Name'].unique():
        county_data = county_analysis[county_analysis['County_Name'] == county]
        charter_count = county_data[county_data['Charter_School'] == 'Yes']['School_Count'].sum()
        traditional_count = county_data[county_data['Charter_School'] == 'No']['School_Count'].sum()
        
        if charter_count >= 5 and traditional_count >= 5:
            counties_with_both.append(county)
    
    county_comparison = county_analysis[county_analysis['County_Name'].isin(counties_with_both)]
    
    fig4 = px.bar(
        county_comparison,
        x='County_Name',
        y='Avg_Absenteeism',
        color='Charter_School',
        title=f'Charter vs Traditional by County (Counties with ≥5 schools of each type)',
        labels={
            'County_Name': 'County',
            'Avg_Absenteeism': 'Average Chronic Absenteeism Rate (%)',
            'Charter_School': 'School Type'
        },
        color_discrete_map={'Yes': '#E74C3C', 'No': '#3498DB'},
        barmode='group'
    )
    
    fig4.update_layout(
        height=600,
        title_x=0.5,
        xaxis_tickangle=-45
    )
    
    fig4.write_html('visualizations//charter_vs_traditional/charter_vs_traditional_by_county.html')
    print("✅ Created: charter_vs_traditional_by_county.html")

def generate_story_insights(df, poverty_df):
    """Generate key insights for the journalism story"""
    print("\n" + "="*80)
    print("KEY STORY INSIGHTS: DO CHARTER SCHOOLS SOLVE THE ATTENDANCE CRISIS?")
    print("="*80)
    
    charter_schools = df[df['Charter_School'] == 'Yes']
    traditional_schools = df[df['Charter_School'] == 'No']
    
    # Overall findings
    charter_avg = charter_schools['ChronicAbsenteeismRate_clean'].mean()
    traditional_avg = traditional_schools['ChronicAbsenteeismRate_clean'].mean()
    overall_difference = charter_avg - traditional_avg
    
    print(f"\n🎯 HEADLINE FINDING:")
    if abs(overall_difference) < 1:
        print(f"Charter and traditional schools show SIMILAR absenteeism rates")
        print(f"→ Charter: {charter_avg:.1f}% vs Traditional: {traditional_avg:.1f}% ({overall_difference:+.1f}pp difference)")
    elif overall_difference > 0:
        print(f"Charter schools have HIGHER absenteeism than traditional schools")
        print(f"→ Charter: {charter_avg:.1f}% vs Traditional: {traditional_avg:.1f}% ({overall_difference:+.1f}pp difference)")
    else:
        print(f"Charter schools have LOWER absenteeism than traditional schools")
        print(f"→ Charter: {charter_avg:.1f}% vs Traditional: {traditional_avg:.1f}% ({overall_difference:+.1f}pp difference)")
    
    # Poverty-controlled insights
    print(f"\n🔍 WHEN CONTROLLING FOR POVERTY:")
    significant_differences = poverty_df[poverty_df['Significant'] == True]
    
    if len(significant_differences) == 0:
        print("→ NO significant differences found when controlling for poverty levels")
        print("→ STORY ANGLE: Poverty, not school type, drives attendance patterns")
    else:
        print("→ Significant differences found in these poverty categories:")
        for _, row in significant_differences.iterrows():
            direction = "HIGHER" if row['Difference'] > 0 else "LOWER"
            print(f"  • {row['Poverty_Level']}: Charter schools have {direction} absenteeism ({row['Difference']:+.1f}pp)")
    
    # Best and worst performing schools
    print(f"\n🏆 TOP PERFORMING CHARTER SCHOOLS (Lowest Absenteeism):")
    top_charter = charter_schools.nsmallest(5, 'ChronicAbsenteeismRate_clean')[
        ['School_Name', 'County_Name', 'ChronicAbsenteeismRate_clean', 'FRPM_Rate']
    ]
    for _, school in top_charter.iterrows():
        print(f"• {school['School_Name']} ({school['County_Name']}): {school['ChronicAbsenteeismRate_clean']:.1f}% absent, {school['FRPM_Rate']:.1f}% FRPM")
    
    print(f"\n🚨 WORST PERFORMING CHARTER SCHOOLS (Highest Absenteeism):")
    worst_charter = charter_schools.nlargest(5, 'ChronicAbsenteeismRate_clean')[
        ['School_Name', 'County_Name', 'ChronicAbsenteeismRate_clean', 'FRPM_Rate']
    ]
    for _, school in worst_charter.iterrows():
        print(f"• {school['School_Name']} ({school['County_Name']}): {school['ChronicAbsenteeismRate_clean']:.1f}% absent, {school['FRPM_Rate']:.1f}% FRPM")
    
    # Policy implications
    print(f"\n📋 POLICY IMPLICATIONS:")
    
    # Calculate correlation between poverty and absenteeism for each school type
    charter_correlation = charter_schools['ChronicAbsenteeismRate_clean'].corr(charter_schools['FRPM_Rate'])
    traditional_correlation = traditional_schools['ChronicAbsenteeismRate_clean'].corr(traditional_schools['FRPM_Rate'])
    
    print(f"→ Poverty-absenteeism correlation:")
    print(f"  • Charter schools: {charter_correlation:.3f}")
    print(f"  • Traditional schools: {traditional_correlation:.3f}")
    
    if abs(charter_correlation - traditional_correlation) < 0.1:
        print(f"→ BOTH school types show similar poverty-absenteeism relationships")
        print(f"→ CONCLUSION: School choice may not address root causes of chronic absenteeism")
    elif charter_correlation < traditional_correlation:
        print(f"→ Charter schools show WEAKER poverty-absenteeism link")
        print(f"→ POTENTIAL: Charter schools may better serve high-poverty students")
    else:
        print(f"→ Traditional schools show WEAKER poverty-absenteeism link")
        print(f"→ FINDING: Traditional schools may be more equitable")

def main():
    """Main analysis function"""
    print("CHARTER VS TRADITIONAL SCHOOLS: ATTENDANCE CRISIS ANALYSIS")
    print("="*80)
    
    # Load and clean data
    df = load_and_clean_data()
    
    # Basic comparison
    basic_comparison_analysis(df)
    
    # Poverty-controlled analysis
    poverty_df = poverty_controlled_analysis(df)
    
    # Create visualizations
    create_visualizations(df, poverty_df)
    
    # Generate story insights
    generate_story_insights(df, poverty_df)
    
    print(f"\n✅ Analysis complete! Check the visualizations/charter_vs_traditional/ folder for interactive charts.")
    print(f"📊 Key files created:")
    print(f"  • charter_vs_traditional_boxplot.html")
    print(f"  • charter_vs_traditional_by_poverty.html") 
    print(f"  • charter_vs_traditional_scatter.html")
    print(f"  • charter_vs_traditional_by_county.html")

if __name__ == "__main__":
    main()
