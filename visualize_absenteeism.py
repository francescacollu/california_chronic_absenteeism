#!/usr/bin/env python3
"""
California Chronic Absenteeism Visualization
Creates interactive plots showing the relationship between absenteeism and poverty
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import plotly.io as pio

# Disable HTML output to console
pio.renderers.default = "browser"

def load_and_prepare_data():
    """Load and clean the dataset for visualization"""
    print("Loading data for visualization...")
    
    # Load your SQL-cleaned dataset
    df = pd.read_csv('data/tot_absenteeism_with_poverty.csv')
    print(f"Loaded dataset: {df.shape[0]:,} rows")
    
    # Clean chronic absenteeism rate (handle asterisks)
    df['ChronicAbsenteeismRate_clean'] = pd.to_numeric(
        df['ChronicAbsenteeismRate'].replace('*', None), 
        errors='coerce'
    )
    
    # Clean FRPM percentage
    df['FRPM_Rate'] = df['Percent_Eligible_FRPM_K_12'].str.replace('%', '').astype(float)
    
    # Remove schools with missing data
    df_clean = df.dropna(subset=['ChronicAbsenteeismRate_clean', 'FRPM_Rate']).copy()
    
    print(f"Schools with complete data: {len(df_clean):,}")
    print(f"Data range - Absenteeism: {df_clean['ChronicAbsenteeismRate_clean'].min():.1f}% to {df_clean['ChronicAbsenteeismRate_clean'].max():.1f}%")
    print(f"Data range - FRPM: {df_clean['FRPM_Rate'].min():.1f}% to {df_clean['FRPM_Rate'].max():.1f}%")
    
    return df_clean

def create_main_scatter_plot(df):
    """Create the main scatter plot: Absenteeism vs FRPM Rate"""
    print("\nCreating main scatter plot...")
    
    # Calculate correlation for the title
    correlation = df['ChronicAbsenteeismRate_clean'].corr(df['FRPM_Rate'])
    
    fig = px.scatter(
        df, 
        x='FRPM_Rate', 
        y='ChronicAbsenteeismRate_clean',
        title=f'California Schools: Chronic Absenteeism vs Poverty Rate<br><sub>Correlation: {correlation:.3f} | {len(df):,} schools</sub>',
        labels={
            'FRPM_Rate': 'Free/Reduced Price Meals Eligibility (%)',
            'ChronicAbsenteeismRate_clean': 'Chronic Absenteeism Rate (%)'
        },
        hover_data={
            'School_Name': True,
            'County_Name': True,
            'Enrollment_K_12': ':,',
            'FRPM_Rate': ':.1f',
            'ChronicAbsenteeismRate_clean': ':.1f'
        },
        opacity=0.6,
        color_discrete_sequence=['#1f77b4']  # Nice blue color
    )
    
    # Trend line temporarily removed - requires statsmodels package
    # Uncomment after installing: pip install statsmodels
    # fig.add_traces(
    #     px.scatter(df, x='FRPM_Rate', y='ChronicAbsenteeismRate_clean', 
    #               trendline='ols', trendline_color_override='red').data[1:]
    # )
    
    # Customize layout
    fig.update_layout(
        width=1000,
        height=600,
        title_x=0.5,  # Center title
        showlegend=False,
        font=dict(size=12),
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    
    # Customize axes
    fig.update_xaxes(
        title_font_size=14,
        tickfont_size=12,
        gridcolor='lightgray',
        range=[0, 100]
    )
    
    fig.update_yaxes(
        title_font_size=14,
        tickfont_size=12,
        gridcolor='lightgray',
        range=[0, df['ChronicAbsenteeismRate_clean'].max() * 1.05]
    )
    
    return fig

def create_poverty_comparison(df):
    """Create comparison between high and low poverty schools"""
    print("Creating poverty comparison...")
    
    # Categorize schools by poverty level
    df['Poverty_Level'] = pd.cut(
        df['FRPM_Rate'], 
        bins=[0, 25, 50, 75, 100], 
        labels=['Low Poverty (0-25%)', 'Moderate Poverty (25-50%)', 
                'High Poverty (50-75%)', 'Very High Poverty (75-100%)'],
        include_lowest=True
    )
    
    fig = px.box(
        df,
        x='Poverty_Level',
        y='ChronicAbsenteeismRate_clean',
        title='Chronic Absenteeism Rates by School Poverty Level',
        labels={
            'Poverty_Level': 'School Poverty Level (FRPM Eligibility)',
            'ChronicAbsenteeismRate_clean': 'Chronic Absenteeism Rate (%)'
        },
        color='Poverty_Level',
        color_discrete_sequence=['#2ecc71', '#f39c12', '#e74c3c', '#8e44ad']
    )
    
    # Add mean points
    means = df.groupby('Poverty_Level')['ChronicAbsenteeismRate_clean'].mean()
    for i, (category, mean_val) in enumerate(means.items()):
        fig.add_shape(
            type="line",
            x0=i-0.4, x1=i+0.4,
            y0=mean_val, y1=mean_val,
            line=dict(color="red", width=3)
        )
    
    fig.update_layout(
        width=1000,
        height=600,
        title_x=0.5,
        showlegend=False,
        font=dict(size=12),
        plot_bgcolor='white'
    )
    
    return fig

def create_county_analysis(df):
    """Create county-level analysis for all 58 counties"""
    print("Creating analysis for all 58 counties...")
    
    # Use all counties
    county_data = df.copy()
    
    # Calculate county averages
    county_stats = county_data.groupby('County_Name').agg({
        'ChronicAbsenteeismRate_clean': 'mean',
        'FRPM_Rate': 'mean',
        'School_Name': 'count'
    }).round(1)
    county_stats.columns = ['Avg_Absenteeism', 'Avg_FRPM', 'School_Count']
    county_stats = county_stats.sort_values('Avg_Absenteeism', ascending=True)
    
    fig = px.scatter(
        county_stats.reset_index(),
        x='Avg_FRPM',
        y='Avg_Absenteeism',
        size='School_Count',
        hover_name='County_Name',
        title='County-Level Analysis: Average Absenteeism vs Poverty<br><sub>All 58 California counties</sub>',
        labels={
            'Avg_FRPM': 'Average FRPM Rate (%)',
            'Avg_Absenteeism': 'Average Chronic Absenteeism Rate (%)',
            'School_Count': 'Number of Schools'
        },
        size_max=30,
        color='Avg_Absenteeism',
        color_continuous_scale='Reds'
    )
    
    fig.update_layout(
        width=1000,
        height=600,
        title_x=0.5,
        font=dict(size=12),
        plot_bgcolor='white'
    )
    
    return fig

def save_visualizations(figs, names):
    """Save visualizations as HTML files"""
    print("\nSaving visualizations...")
    
    # Create visualizations directory if it doesn't exist
    os.makedirs("visualizations", exist_ok=True)
    
    for fig, name in zip(figs, names):
        filename = f"{name}.html"
        filepath = f"visualizations/{filename}"
        fig.write_html(filepath, config={'displayModeBar': False})
        print(f"✅ Saved: {filepath}")

def main():
    """Main visualization pipeline"""
    print("California Chronic Absenteeism Visualization")
    print("=" * 50)
    
    # Load and prepare data
    df = load_and_prepare_data()
    
    # Create visualizations
    print("\n" + "=" * 50)
    print("CREATING VISUALIZATIONS")
    print("=" * 50)
    
    # 1. Main scatter plot
    fig1 = create_main_scatter_plot(df)
    fig1.show(config={'displayModeBar': False})
    print("✅ Main scatter plot opened in browser")
    
    # 2. Poverty level comparison
    fig2 = create_poverty_comparison(df)
    fig2.show(config={'displayModeBar': False})
    print("✅ Poverty comparison plot opened in browser")
    
    # 3. County analysis
    fig3 = create_county_analysis(df)
    fig3.show(config={'displayModeBar': False})
    print("✅ County analysis plot opened in browser")
    
    # Save all visualizations
    save_visualizations(
        [fig1, fig2, fig3],
        ['absenteeism_vs_poverty_scatter', 'poverty_level_comparison', 'county_analysis']
    )
    
    print("\n" + "=" * 50)
    print("VISUALIZATION COMPLETE!")
    print("=" * 50)
    print("✅ Interactive plots displayed in browser")
    print("✅ HTML files saved for sharing")
    print("✅ Ready for your data journalism story!")
    
    return df, [fig1, fig2, fig3]

if __name__ == "__main__":
    data, figures = main()
