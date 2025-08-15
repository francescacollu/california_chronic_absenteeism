#!/usr/bin/env python3
"""
Grade Level Patterns Analysis - The Attendance Cliff
Explores when students start missing school across different grade levels
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

def load_and_prepare_grade_data():
    """Load and clean the grade-level absenteeism dataset"""
    print("Loading grade-level absenteeism data...")
    
    # Load the grade-level dataset
    df = pd.read_csv('data/grades_absenteeism.csv')
    print(f"Loaded dataset: {df.shape[0]:,} rows")
    
    # Clean chronic absenteeism rate (handle asterisks)
    df['ChronicAbsenteeismRate_clean'] = pd.to_numeric(
        df['ChronicAbsenteeismRate'].replace('*', None), 
        errors='coerce'
    )
    
    # Clean enrollment data
    df['Enrollment_clean'] = pd.to_numeric(
        df['ChronicAbsenteeismEligibleCumulativeEnrollment'], 
        errors='coerce'
    )
    
    # Remove rows with missing critical data
    df_clean = df.dropna(subset=['ChronicAbsenteeismRate_clean', 'Enrollment_clean']).copy()
    
    # Filter out very small grade cohorts (< 10 students) for statistical reliability
    df_clean = df_clean[df_clean['Enrollment_clean'] >= 10].copy()
    
    print(f"Grade-level records with complete data: {len(df_clean):,}")
    print(f"Grade categories available: {sorted(df_clean['Reporting_Category'].unique())}")
    
    return df_clean

def categorize_grade_levels(df):
    """Categorize and label grade levels for analysis"""
    print("\nCategorizing grade levels...")
    
    # Define grade level categories with proper ordering
    grade_mapping = {
        'GR13': 'Early Elementary (1-3)',
        'GR46': 'Upper Elementary (4-6)', 
        'GR78': 'Middle School (7-8)',
        'GR912': 'High School (9-12)'
    }
    
    # Filter to only include the main grade categories
    df = df[df['Reporting_Category'].isin(grade_mapping.keys())].copy()
    
    # Add readable grade level names
    df['Grade_Level'] = df['Reporting_Category'].map(grade_mapping)
    
    # Add numeric ordering for proper sorting
    grade_order = {
        'Early Elementary (1-3)': 1,
        'Upper Elementary (4-6)': 2, 
        'Middle School (7-8)': 3,
        'High School (9-12)': 4
    }
    df['Grade_Order'] = df['Grade_Level'].map(grade_order)
    
    # Show distribution
    grade_dist = df['Grade_Level'].value_counts()
    print("\nGrade level distribution:")
    for grade in sorted(grade_dist.index, key=lambda x: grade_order[x]):
        count = grade_dist[grade]
        pct = count / len(df) * 100
        print(f"• {grade}: {count:,} records ({pct:.1f}%)")
    
    return df

def analyze_attendance_cliff(df):
    """Analyze the attendance cliff across grade levels"""
    print("\n" + "="*60)
    print("THE ATTENDANCE CLIFF ANALYSIS")
    print("="*60)
    
    # Calculate statistics by grade level
    grade_stats = df.groupby(['Grade_Level', 'Grade_Order']).agg({
        'ChronicAbsenteeismRate_clean': ['mean', 'median', 'std', 'count'],
        'Enrollment_clean': ['sum', 'mean']
    }).round(2)
    
    # Flatten column names
    grade_stats.columns = ['_'.join(col).strip() for col in grade_stats.columns]
    grade_stats = grade_stats.sort_values('Grade_Order')
    
    print("\nChronic Absenteeism by Grade Level:")
    print("-" * 50)
    
    previous_rate = None
    for (grade_level, _), stats in grade_stats.iterrows():
        avg_rate = stats['ChronicAbsenteeismRate_clean_mean']
        median_rate = stats['ChronicAbsenteeismRate_clean_median']
        total_students = stats['Enrollment_clean_sum']
        record_count = stats['ChronicAbsenteeismRate_clean_count']
        
        print(f"\n{grade_level}:")
        print(f"  • Average absenteeism: {avg_rate:.1f}%")
        print(f"  • Median absenteeism: {median_rate:.1f}%")
        print(f"  • Total students: {total_students:,.0f}")
        print(f"  • School records: {record_count:.0f}")
        
        # Calculate cliff (increase from previous grade)
        if previous_rate is not None:
            cliff = avg_rate - previous_rate
            if cliff > 0:
                print(f"  • 📈 CLIFF: +{cliff:.1f} points from previous level")
            else:
                print(f"  • 📉 IMPROVEMENT: {cliff:.1f} points from previous level")
        
        previous_rate = avg_rate
    
    return grade_stats

def analyze_transition_periods(df):
    """Analyze critical transition periods"""
    print("\n" + "="*60)
    print("CRITICAL TRANSITION PERIODS")
    print("="*60)
    
    # Calculate average rates for each transition
    grade_averages = df.groupby('Grade_Level')['ChronicAbsenteeismRate_clean'].mean()
    
    # Sort by grade order
    grade_order = {
        'Early Elementary (1-3)': 1,
        'Upper Elementary (4-6)': 2, 
        'Middle School (7-8)': 3,
        'High School (9-12)': 4
    }
    grade_averages = grade_averages.reindex(
        sorted(grade_averages.index, key=lambda x: grade_order[x])
    )
    
    print("\nTransition Analysis:")
    print("-" * 30)
    
    transitions = []
    grade_list = list(grade_averages.index)
    
    for i in range(len(grade_list) - 1):
        current_grade = grade_list[i]
        next_grade = grade_list[i + 1]
        
        current_rate = grade_averages[current_grade]
        next_rate = grade_averages[next_grade]
        
        change = next_rate - current_rate
        pct_change = (change / current_rate) * 100
        
        transition_name = f"{current_grade} → {next_grade}"
        transitions.append({
            'transition': transition_name,
            'change': change,
            'pct_change': pct_change,
            'from_rate': current_rate,
            'to_rate': next_rate
        })
        
        print(f"\n{transition_name}:")
        print(f"  From: {current_rate:.1f}% → To: {next_rate:.1f}%")
        print(f"  Change: {change:+.1f} percentage points ({pct_change:+.1f}%)")
        
        if abs(change) > 5:
            if change > 0:
                print(f"  🚨 MAJOR CLIFF: Significant increase in absenteeism")
            else:
                print(f"  ✅ MAJOR IMPROVEMENT: Significant decrease in absenteeism")
    
    # Find the biggest cliff
    biggest_cliff = max(transitions, key=lambda x: x['change'])
    print(f"\n💥 BIGGEST ATTENDANCE CLIFF:")
    print(f"   {biggest_cliff['transition']}")
    print(f"   {biggest_cliff['change']:+.1f} percentage points ({biggest_cliff['pct_change']:+.1f}%)")
    
    return transitions

def analyze_school_level_patterns(df):
    """Analyze patterns within individual schools across grades"""
    print("\n" + "="*60)
    print("WITHIN-SCHOOL GRADE PATTERNS")
    print("="*60)
    
    # Find schools that have multiple grade levels
    school_grades = df.groupby(['School_Name', 'County_Name']).agg({
        'Grade_Level': lambda x: list(x.unique()),
        'ChronicAbsenteeismRate_clean': 'mean'
    })
    
    # Filter schools with at least 3 different grade levels
    multi_grade_schools = school_grades[
        school_grades['Grade_Level'].apply(len) >= 3
    ].copy()
    
    print(f"\nSchools with 3+ grade levels: {len(multi_grade_schools):,}")
    
    if len(multi_grade_schools) > 0:
        # Analyze a sample of schools to show within-school patterns
        sample_schools = multi_grade_schools.head(10)
        
        print(f"\nSample within-school patterns:")
        print("-" * 35)
        
        for (school, county), data in sample_schools.iterrows():
            school_data = df[df['School_Name'] == school].copy()
            school_data = school_data.sort_values('Grade_Order')
            
            print(f"\n{school} ({county}):")
            grade_rates = []
            for _, row in school_data.iterrows():
                rate = row['ChronicAbsenteeismRate_clean']
                grade = row['Grade_Level']
                print(f"  • {grade}: {rate:.1f}%")
                grade_rates.append(rate)
            
            # Calculate if there's a clear upward trend
            if len(grade_rates) >= 3:
                trend = "increasing" if grade_rates[-1] > grade_rates[0] else "decreasing"
                change = grade_rates[-1] - grade_rates[0]
                print(f"  → Overall trend: {trend} ({change:+.1f} points)")

def create_grade_visualizations(df):
    """Create visualizations for grade level patterns"""
    print("\nCreating grade level visualizations...")
    
    # Create output directory
    os.makedirs('visualizations/grade_patterns', exist_ok=True)
    
    # Calculate averages for plotting
    grade_averages = df.groupby(['Grade_Level', 'Grade_Order']).agg({
        'ChronicAbsenteeismRate_clean': ['mean', 'std', 'count'],
        'Enrollment_clean': 'sum'
    }).reset_index()
    
    # Flatten columns
    grade_averages.columns = ['Grade_Level', 'Grade_Order', 'Avg_Rate', 'Std_Rate', 'Count', 'Total_Students']
    grade_averages = grade_averages.sort_values('Grade_Order')
    
    # 1. Line chart showing the attendance cliff
    fig1 = px.line(
        grade_averages,
        x='Grade_Level',
        y='Avg_Rate',
        title='The Attendance Cliff: Chronic Absenteeism by Grade Level',
        labels={
            'Grade_Level': 'Grade Level',
            'Avg_Rate': 'Average Chronic Absenteeism Rate (%)'
        },
        markers=True,
        line_shape='linear'
    )
    
    # Add data labels
    fig1.update_traces(
        texttemplate='%{y:.1f}%',
        textposition='top center',
        marker=dict(size=10),
        line=dict(width=4)
    )
    
    fig1.update_layout(
        height=500,
        title_x=0.5,
        showlegend=False,
        xaxis_tickangle=-45
    )
    
    # 2. Box plot showing distribution by grade level
    fig2 = px.box(
        df,
        x='Grade_Level',
        y='ChronicAbsenteeismRate_clean',
        title='Distribution of Chronic Absenteeism Rates by Grade Level',
        labels={
            'Grade_Level': 'Grade Level',
            'ChronicAbsenteeismRate_clean': 'Chronic Absenteeism Rate (%)'
        },
        color='Grade_Level',
        color_discrete_sequence=['#FF9999', '#66B2FF', '#99FF99', '#FFB366']
    )
    
    fig2.update_layout(
        height=500,
        title_x=0.5,
        showlegend=False,
        xaxis_tickangle=-45
    )
    
    # 3. Bar chart with student counts
    fig3 = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Average Absenteeism Rate', 'Total Students'),
        vertical_spacing=0.15
    )
    
    # Add absenteeism rate bars
    fig3.add_trace(
        go.Bar(
            x=grade_averages['Grade_Level'],
            y=grade_averages['Avg_Rate'],
            name='Absenteeism Rate (%)',
            marker_color=['#FF9999', '#66B2FF', '#99FF99', '#FFB366'],
            text=[f'{rate:.1f}%' for rate in grade_averages['Avg_Rate']],
            textposition='outside'
        ),
        row=1, col=1
    )
    
    # Add student count bars
    fig3.add_trace(
        go.Bar(
            x=grade_averages['Grade_Level'],
            y=grade_averages['Total_Students'],
            name='Total Students',
            marker_color=['#FF9999', '#66B2FF', '#99FF99', '#FFB366'],
            text=[f'{int(students):,}' for students in grade_averages['Total_Students']],
            textposition='outside'
        ),
        row=2, col=1
    )
    
    fig3.update_layout(
        height=700,
        title_text='Chronic Absenteeism and Student Population by Grade Level',
        title_x=0.5,
        showlegend=False
    )
    
    fig3.update_xaxes(tickangle=-45, row=1, col=1)
    fig3.update_xaxes(tickangle=-45, row=2, col=1)
    fig3.update_yaxes(title_text='Absenteeism Rate (%)', row=1, col=1)
    fig3.update_yaxes(title_text='Number of Students', row=2, col=1)
    
    # Save visualizations
    fig1.write_html('visualizations/grade_patterns/attendance_cliff_line.html')
    fig2.write_html('visualizations/grade_patterns/absenteeism_distribution_by_grade.html')
    fig3.write_html('visualizations/grade_patterns/grade_overview_combined.html')
    
    print("✅ Visualizations saved to visualizations/grade_patterns/ folder")
    
    return fig1, fig2, fig3

def generate_story_insights(df, grade_stats, transitions):
    """Generate key insights for the attendance cliff story"""
    print("\n" + "="*60)
    print("KEY STORY INSIGHTS: THE ATTENDANCE CLIFF")
    print("="*60)
    
    # Calculate key metrics
    grade_averages = df.groupby('Grade_Level')['ChronicAbsenteeismRate_clean'].mean()
    grade_order = {
        'Early Elementary (1-3)': 1,
        'Upper Elementary (4-6)': 2, 
        'Middle School (7-8)': 3,
        'High School (9-12)': 4
    }
    grade_averages = grade_averages.reindex(
        sorted(grade_averages.index, key=lambda x: grade_order[x])
    )
    
    early_elem = grade_averages['Early Elementary (1-3)']
    upper_elem = grade_averages['Upper Elementary (4-6)']
    middle = grade_averages['Middle School (7-8)']
    high = grade_averages['High School (9-12)']
    
    print(f"\n📊 THE ATTENDANCE CLIFF REVEALED:")
    print(f"• Early Elementary (1-3): {early_elem:.1f}% chronic absenteeism")
    print(f"• Upper Elementary (4-6): {upper_elem:.1f}% chronic absenteeism")
    print(f"• Middle School (7-8): {middle:.1f}% chronic absenteeism")
    print(f"• High School (9-12): {high:.1f}% chronic absenteeism")
    
    # Calculate total cliff
    total_cliff = high - early_elem
    print(f"\n💥 TOTAL CLIFF: {total_cliff:.1f} percentage points from early elementary to high school")
    
    # Find the steepest cliff
    biggest_cliff = max(transitions, key=lambda x: x['change'])
    print(f"\n🚨 STEEPEST CLIFF: {biggest_cliff['transition']}")
    print(f"   Jump of {biggest_cliff['change']:.1f} percentage points ({biggest_cliff['pct_change']:.1f}% increase)")
    
    # Student impact numbers
    total_students = df.groupby('Grade_Level')['Enrollment_clean'].sum()
    high_school_students = total_students['High School (9-12)']
    high_school_rate = high
    
    affected_students = high_school_students * (high_school_rate / 100)
    print(f"\n👥 STUDENT IMPACT:")
    print(f"• High school students affected: ~{affected_students:,.0f} chronically absent")
    print(f"• Out of {high_school_students:,.0f} total high school students")
    
    # Early warning signs
    elem_to_middle = middle - upper_elem
    middle_to_high = high - middle
    
    print(f"\n⚠️  EARLY WARNING SIGNS:")
    if elem_to_middle > 2:
        print(f"• Elementary to Middle School jump: {elem_to_middle:.1f} points")
        print("  → Middle school transition is a critical intervention point")
    
    if middle_to_high > elem_to_middle:
        print(f"• Middle to High School jump: {middle_to_high:.1f} points")
        print("  → High school transition is the biggest challenge")
    else:
        print(f"• Middle to High School jump: {middle_to_high:.1f} points")
        print("  → Problems may start earlier in middle school")
    
    # Story angles
    print(f"\n📰 STORY ANGLES:")
    print("• 'The Attendance Cliff': Dramatic increase from elementary to high school")
    print("• 'Lost in Transition': Critical periods when students start missing school")
    if elem_to_middle > middle_to_high:
        print("• 'Middle School Crisis': The biggest jump happens entering middle school")
    else:
        print("• 'High School Challenge': The steepest cliff is entering high school")
    print("• 'Early Intervention': Catching problems before they become chronic")

def main():
    """Main analysis pipeline for grade level patterns"""
    print("California Grade Level Patterns Analysis - The Attendance Cliff")
    print("="*65)
    
    # Load and prepare data
    df = load_and_prepare_grade_data()
    
    # Categorize grade levels
    df = categorize_grade_levels(df)
    
    # Analyze the attendance cliff
    grade_stats = analyze_attendance_cliff(df)
    
    # Analyze transition periods
    transitions = analyze_transition_periods(df)
    
    # Analyze within-school patterns
    analyze_school_level_patterns(df)
    
    # Create visualizations
    create_grade_visualizations(df)
    
    # Generate story insights
    generate_story_insights(df, grade_stats, transitions)
    
    print("\n" + "="*60)
    print("GRADE PATTERNS ANALYSIS COMPLETE!")
    print("="*60)
    print("✅ Check visualizations/grade_patterns/ folder for interactive charts")
    print("✅ Use insights above for your 'attendance cliff' story")
    
    return df, grade_stats, transitions

if __name__ == "__main__":
    data, stats, transitions = main()
