import pandas as pd
import numpy as np
from scipy.interpolate import PchipInterpolator # Curve drawer
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

def weekly_to_daily_hybrid(weekly_cases, smooth_sigma=1.0, noise_shape_factor=0.5):
    
    # Step 1: PCHIP interpolation for smooth trend
    weeks = np.arange(len(weekly_cases))
    daily_points = np.linspace(0, len(weekly_cases) - 1, len(weekly_cases) * 7)
    
    interpolator = PchipInterpolator(weeks, weekly_cases) #learns how to draw a smooth curve through them
    daily_trend = interpolator(daily_points) #Get daily values 
    daily_trend = np.maximum(daily_trend, 0)  # Ensure non-negative
    
    # Step 2: Add realistic daily variation using Gamma distribution
    daily_values = []
    
    for week_idx in range(len(weekly_cases)):
        start_idx = week_idx * 7
        week_trend = daily_trend[start_idx:start_idx + 7]
        weekly_total = weekly_cases[week_idx]  # Get original weekly total
        
        if weekly_total == 0:
            # If weekly total is zero, all days are zero
            daily_values.extend([0.0] * 7)
            continue
        
        # Generate daily values with Gamma-distributed noise
        # Shape parameter based on trend + small constant for stability
        shape_params = np.maximum(week_trend * noise_shape_factor + 0.1, 0.1)
        daily_with_noise = np.random.gamma(shape=shape_params, scale=1.0)
        
        # Normalize to preserve weekly total
        noise_sum = daily_with_noise.sum()
        if noise_sum > 0:
            daily_with_noise = daily_with_noise * (weekly_total / noise_sum)
        else:
            daily_with_noise = np.ones(7) * (weekly_total / 7)
        
        daily_values.extend(daily_with_noise)
    
    daily_values = np.array(daily_values)
    
    # Step 3: Smooth to remove artificial discontinuities
    daily_values = gaussian_filter1d(daily_values, sigma=smooth_sigma)
    
    # Step 4: Rescale to preserve weekly totals EXACTLY
    for week_idx in range(len(weekly_cases)):
        start_idx = week_idx * 7
        week_data = daily_values[start_idx:start_idx + 7]
        week_sum = week_data.sum()
        
        if week_sum > 0:
            scaling_factor = weekly_cases[week_idx] / week_sum
            daily_values[start_idx:start_idx + 7] *= scaling_factor
        else:
            # If smoothing resulted in zeros, distribute evenly
            daily_values[start_idx:start_idx + 7] = weekly_cases[week_idx] / 7
    
    return daily_values


def weekly_to_daily_spline(weekly_cases, smooth_sigma=1.5):

    
    weeks = np.arange(len(weekly_cases))
    daily_points = np.linspace(0, len(weekly_cases) - 1, len(weekly_cases) * 7)
    
    interpolator = PchipInterpolator(weeks, weekly_cases)
    daily_values = interpolator(daily_points)
    daily_values = np.maximum(daily_values, 0)
    
    # Smooth
    daily_values = gaussian_filter1d(daily_values, sigma=smooth_sigma)
    
    # Rescale to preserve weekly totals
    for week_idx in range(len(weekly_cases)):
        start_idx = week_idx * 7
        week_data = daily_values[start_idx:start_idx + 7]
        week_sum = week_data.sum()
        
        if week_sum > 0:
            scaling_factor = weekly_cases[week_idx] / week_sum
            daily_values[start_idx:start_idx + 7] *= scaling_factor
        else:
            daily_values[start_idx:start_idx + 7] = weekly_cases[week_idx] / 7
    
    return daily_values


def validate_conversion(weekly_cases, daily_cases):

    print("\n" + "="*60)
    print("VALIDATION REPORT")
    print("="*60)
    
    max_error = 0
    errors = []
    
    for week_idx in range(len(weekly_cases)):
        start_idx = week_idx * 7
        daily_sum = daily_cases[start_idx:start_idx + 7].sum()
        weekly_total = weekly_cases[week_idx]
        error = abs(daily_sum - weekly_total)
        errors.append(error)
        
        if error > max_error:
            max_error = error
    
    print(f"Total weeks: {len(weekly_cases)}")
    print(f"Total days: {len(daily_cases)}")
    print(f"Original weekly total: {weekly_cases.sum():.2f}")
    print(f"Converted daily total: {daily_cases.sum():.2f}")
    print(f"Maximum weekly error: {max_error:.6f}")
    print(f"Mean weekly error: {np.mean(errors):.6f}")
    print(f"Conservation accuracy: {100 - (abs(weekly_cases.sum() - daily_cases.sum()) / weekly_cases.sum() * 100):.6f}%")
    print(f"\nDaily statistics:")
    print(f"  Mean: {np.mean(daily_cases):.2f}")
    print(f"  Std: {np.std(daily_cases):.2f}")
    print(f"  Min: {np.min(daily_cases):.2f}")
    print(f"  Max: {np.max(daily_cases):.2f}")
    print("="*60 + "\n")


def visualize_conversion(weekly_df, daily_df, start_idx=0, num_weeks=12):
  
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Plot 1: Sample period comparison
    end_idx = start_idx + num_weeks * 7
    sample_daily = daily_df.iloc[start_idx:end_idx]
    
    axes[0].plot(sample_daily['Date'], sample_daily['Daily_Cases'], 
                 'o-', label='Daily Cases', markersize=3, linewidth=1.5, color='#2E86AB')
    
    # Add weekly totals as bars
    week_starts = range(start_idx, end_idx, 7)
    weekly_totals = [daily_df.iloc[i:i+7]['Daily_Cases'].sum() for i in week_starts]
    week_dates = [daily_df.iloc[i]['Date'] for i in week_starts]
    
    axes[0].bar(week_dates, weekly_totals, width=6, alpha=0.3, 
                label='Weekly Total (should match original)', color='#F24236')
    
    axes[0].set_xlabel('Date', fontsize=11)
    axes[0].set_ylabel('Dengue Cases', fontsize=11)
    axes[0].set_title(f'Daily Dengue Cases - Sample Period ({num_weeks} weeks)', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)
    
    # Plot 2: Full time series
    axes[1].plot(daily_df['Date'], daily_df['Daily_Cases'], 
                 linewidth=1, color='red', alpha=0.8)
    axes[1].set_xlabel('Date', fontsize=11)
    axes[1].set_ylabel('Daily Cases', fontsize=11)
    axes[1].set_title('Complete Daily Dengue Cases Time Series (2008-2024)', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    #plt.savefig('dengue_daily_conversion.png', dpi=300, bbox_inches='tight')
    print("Visualization saved as 'dengue_daily_conversion.png'")
    plt.show()


def main():
    
    print("\n" + "="*60)
    print("WEEKLY TO DAILY DENGUE CASES CONVERTER")
    print("="*60)
    
    # Load weekly data
    print("\nLoading weekly data...")
    weekly_df = pd.read_csv('dengue_2008_2024_clean.csv')
    print(f"Loaded {len(weekly_df)} weeks of data ({weekly_df['year'].min()}-{weekly_df['year'].max()})")
    
    weekly_cases = weekly_df['dengue_cases'].values
    
    # Convert to daily using hybrid method (best for PINN)
    print("\nConverting to daily cases using HYBRID method...")
    print("(PCHIP interpolation + Gamma noise + exact preservation)")
    
    np.random.seed(42)  # For reproducibility
    daily_cases = weekly_to_daily_hybrid(weekly_cases, smooth_sigma=1.0, noise_shape_factor=0.5)
    
    # Generate dates
    # ISO week 1 of 2006 starts on 2006-01-01 (Monday)
    start_date = datetime(2008, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(len(daily_cases))]
    
    # Create daily DataFrame
    daily_df = pd.DataFrame({
        'Date': dates,
        'Daily_Cases': daily_cases
    })
    
    # Validate conversion
    validate_conversion(weekly_cases, daily_cases)
    
    # Save to CSV
    output_file = 'daily_dengue_cases.csv'
    daily_df.to_csv(output_file, index=False)
    print(f"Daily data saved to '{output_file}'")
    
    # Also save with more precision for ML training
    output_file_detailed = 'daily_dengue_cases_detailed.csv'
    daily_df_detailed = daily_df.copy()
    daily_df_detailed['Daily_Cases'] = daily_df_detailed['Daily_Cases'].apply(lambda x: f'{x:.6f}')
    daily_df_detailed.to_csv(output_file_detailed, index=False)
    print(f"Detailed daily data saved to '{output_file_detailed}'")
    
    # Print sample
    print("\nSample of daily data (first 14 days):")
    print(daily_df.head(14).to_string(index=False))
    
    # Visualize
    print("\nGenerating visualization...")
    try:
        visualize_conversion(weekly_df, daily_df, start_idx=0, num_weeks=12)
    except Exception as e:
        print(f"Visualization skipped: {e}")
    
    # ========== NEW PLOT WITH TWO Y-AXES ==========
    print("\nGenerating combined weekly and daily plot with two y-axes...")
    
    # Create proper datetime from year and week (ISO week format)
    weekly_df_plot = weekly_df.copy()
    weekly_df_plot["weeks"] = pd.to_datetime(
        weekly_df_plot["year"].astype(str) + "-" + 
        weekly_df_plot["weeks"].astype(str) + "-1",
        format="%G-%V-%u"   # ISO year-week-weekday
    )
    
    # Sort by date (important!)
    weekly_df_plot = weekly_df_plot.sort_values("weeks")
    
    # Create figure with twin axes
    fig, ax1 = plt.subplots(figsize=(14, 6))
    
    # Left y-axis: Weekly dengue cases (blue)
    ax1.plot(weekly_df_plot["weeks"], weekly_df_plot["dengue_cases"], 
         linewidth=0, color='blue', alpha=0.8, 
         label='Weekly Cases', marker='o', markersize=3)
    ax1.set_xlabel("Year", fontsize=12)
    ax1.set_ylabel("Weekly Dengue Cases", fontsize=12, color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.grid(alpha=0.3)
    
    # Right y-axis: Daily dengue cases (red)
    ax2 = ax1.twinx()
    ax2.plot(daily_df['Date'], daily_df['Daily_Cases'], 
             linewidth=0.8, color='red', alpha=0.6, label='Daily Cases')
    ax2.set_ylabel("Daily Dengue Cases", fontsize=12, color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    
    # Title and formatting
    plt.title("Weekly vs Daily Dengue Cases (2008–2024)", 
              fontsize=14, fontweight='bold')
    
    # Rotate x-axis labels for better readability
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # Add legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.tight_layout()
    plt.savefig('weekly_vs_daily_dengue_cases.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Combined plot saved as 'weekly_vs_daily_dengue_cases.png'")
    print("="*60)

if __name__ == "__main__":
    main()
