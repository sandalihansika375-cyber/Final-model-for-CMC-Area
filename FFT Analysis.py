import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# ==============================
# LOAD DATA
# ==============================
data = pd.read_csv("Final weekly data 2008 to 2024.csv")

# Convert week_start to datetime
data["date"] = pd.to_datetime(data["week_start"])

# Sort by date
data = data.sort_values("date")

# Set index
data = data.set_index("date")

# ==============================
# FUNCTION TO COMPUTE AND PLOT FFT
# ==============================
def plot_fft_seasonality(series, title, color, ax, max_period_weeks=208):

    # Fill missing values
    series_clean = series.ffill().bfill()
    
    # Convert to numpy
    y = series_clean.values
    n = len(y)
    
    # Remove mean for better frequency analysis
    y = y - np.mean(y)
    
    # ==============================
    # FFT COMPUTATION
    # ==============================
    fft_result = np.fft.fft(y)
    Y = np.abs(fft_result) / n
    
    # Weekly sampling (d=1 week)
    freq = np.fft.fftfreq(n, d=1)
    
    # Keep only positive frequencies
    positive_freqs = freq[:n//2]
    positive_Y = Y[:n//2]
    
    # Normalize to maximum (relative amplitude as in Figure 3.7)
    relative_amplitude = positive_Y / np.max(positive_Y)
    
    # Convert frequency to period (weeks)
    periods = 1 / positive_freqs[1:]  # Skip zero frequency
    relative_amplitude = relative_amplitude[1:]
    
    # Remove invalid values
    valid = np.isfinite(periods)
    periods = periods[valid]
    relative_amplitude = relative_amplitude[valid]
    
    # Limit to max_period_weeks
    mask = periods <= max_period_weeks
    periods_filtered = periods[mask]
    amplitude_filtered = relative_amplitude[mask]
    
    # ==============================
    # FIND DOMINANT PEAKS
    # ==============================
    # Find peaks in the spectrum
    if len(amplitude_filtered) > 10:  # Ensure enough data points
        peaks, properties = find_peaks(amplitude_filtered, 
                                       height=0.3,  # Minimum height
                                       distance=5)  # Minimum distance between peaks
        
        peak_periods = periods_filtered[peaks]
        peak_amplitudes = amplitude_filtered[peaks]
        
        # Sort peaks by amplitude (highest first)
        sorted_idx = np.argsort(peak_amplitudes)[::-1]
        peak_periods = peak_periods[sorted_idx]
        peak_amplitudes = peak_amplitudes[sorted_idx]
    else:
        peak_periods = np.array([])
        peak_amplitudes = np.array([])
    
    # ==============================
    # CREATE PLOT (similar to Figure 3.7)
    # ==============================
    # Stem plot - use solid line and circle marker, then set color separately
    markerline, stemlines, baseline = ax.stem(periods_filtered, amplitude_filtered, 
                                               linefmt='-',  # Just the line style
                                               markerfmt='o',  # Just the marker style
                                               basefmt=' ')
    
    # Set colors after creation
    plt.setp(stemlines, 'color', color, 'linewidth', 0.8)
    plt.setp(markerline, 'color', color, 'markersize', 4)
    
    # Highlight top 2 peaks
    for i in range(min(2, len(peak_periods))):
        ax.plot(peak_periods[i], peak_amplitudes[i], 'ro', markersize=8, zorder=5)
        ax.annotate(f'{peak_periods[i]:.0f}w', 
                   xy=(peak_periods[i], peak_amplitudes[i]),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, fontweight='bold', color='red')
    
    # Customize plot
    ax.set_xlabel("Time (weeks)", fontsize=12)
    ax.set_ylabel("Relative Fourier amplitude", fontsize=12)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(0, max_period_weeks)
    ax.set_ylim(0, 1.05)
    
    # Add horizontal line at 0.5 for reference
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
    
    # Add vertical lines for common periods
    for period in [52, 104, 156, 208]:  # 1, 2, 3, 4 years
        if period <= max_period_weeks:
            ax.axvline(x=period, color='gray', linestyle=':', alpha=0.3, linewidth=0.8)
    
    return periods_filtered, amplitude_filtered, peak_periods, peak_amplitudes

# ==============================
# CREATE SUBPLOTS (similar to Figure 3.7 layout)
# ==============================
fig, axes = plt.subplots(2, 2, figsize=(16, 5))
axes = axes.flatten()

# Define variables to analyze (now using Rainfall instead of PRECTOTCORR)
variables = {
    'dengue_cases': {'name': 'Dengue Cases', 'color': 'blue'},
    'Temperature': {'name': 'Temperature (°C)', 'color': 'red'},
    'Rainfall': {'name': 'Rainfall (mm/week)', 'color': 'green'},
    'Humidity': {'name': 'Humidity (%)', 'color': 'purple'}
}

# Store results
results = {}

# Plot FFT for each variable
for idx, (var_name, var_info) in enumerate(variables.items()):
    if var_name in data.columns:
        periods, amplitude, peak_periods, peak_amplitudes = plot_fft_seasonality(
            data[var_name], 
            var_info['name'], 
            var_info['color'], 
            axes[idx],
            max_period_weeks=208  # 4 years (as in Figure 3.7)
        )
        results[var_name] = {
            'periods': periods,
            'amplitude': amplitude,
            'peak_periods': peak_periods,
            'peak_amplitudes': peak_amplitudes
        }

plt.suptitle('Seasonality Analysis using FFT (2008-2024)', fontsize=16, fontweight='bold')
plt.tight_layout()

plt.savefig("CMC__colored.png",
            dpi=300,
            bbox_inches='tight')
plt.show()

