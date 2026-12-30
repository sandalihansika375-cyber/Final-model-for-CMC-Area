# ==========================================================
# WAVELET & CROSS WAVELET ANALYSIS
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pycwt as wavelet
from scipy import signal
import warnings
warnings.filterwarnings("ignore")

# ----------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------

df = pd.read_csv("Final weekly data 2008 to 2024.csv")
df['week_start'] = pd.to_datetime(df['week_start'])
df = df.sort_values("week_start")

# Variables
dengue = df['dengue_cases'].values
rain = df['Rainfall'].values
temp = df['Temperature'].values
humidity = df['Humidity'].values

# Remove missing values
mask = ~np.isnan(dengue) & ~np.isnan(rain) & ~np.isnan(temp) & ~np.isnan(humidity)

dengue = dengue[mask]
rain = rain[mask]
temp = temp[mask]
humidity = humidity[mask]

time = df['week_start'].dt.year + (df['week_start'].dt.dayofyear / 365.25)
time = time.values[mask]

dt = 1  # weekly data

# ----------------------------------------------------------
# 2. PREPROCESS
# ----------------------------------------------------------

def preprocess(x):
    x = signal.detrend(x)
    return (x - np.mean(x)) / np.std(x)

dengue = preprocess(dengue)
rain = preprocess(rain)
temp = preprocess(temp)
humidity = preprocess(humidity)

# ----------------------------------------------------------
# 3. WAVELET PARAMETERS
# ----------------------------------------------------------

mother = wavelet.Morlet(6)
dj = 1/12
s0 = 2 * dt
N = len(dengue)
J = int(np.log2(N * dt / s0) / dj)

# ----------------------------------------------------------
# 4. WAVELET POWER FUNCTION
# ----------------------------------------------------------

def compute_wavelet(series):

    W, scales, freq, coi, fft, fftfreqs = wavelet.cwt(
        series, dt, dj=dj, s0=s0, J=J, wavelet=mother
    )

    power = (np.abs(W))**2
    period = 1 / freq

    return power, period, coi

# ----------------------------------------------------------
# 5. WAVELET POWER FIGURE (4 SUBFIGURES)
# ----------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(16,10))

variables = [
    (dengue, "Dengue Cases"),
    (rain, "Rainfall"),
    (temp, "Temperature"),
    (humidity, "Humidity")
]

for ax, (series, label) in zip(axes.flatten(), variables):

    power, period, coi = compute_wavelet(series)

    im = ax.contourf(time, period, power, 100, cmap='jet')

    ax.set_yscale('log')
    ax.set_yticks([4, 8, 16, 32, 64])
    ax.set_yticklabels([4, 8, 16, 32, 64])

    ax.set_ylim(1, 64)
    ax.invert_yaxis()

    ax.set_title(label, fontsize=12)

    # Axis labels
    ax.set_xlabel("Time (Weeks)", fontsize=10)
    ax.set_ylabel("Period (Weeks)", fontsize=10)

    ax.fill_between(time, coi, period.max(),
                    color='white', alpha=0.4)

# Adjust layout
plt.tight_layout(rect=[0, 0, 0.92, 1])

# Right-side colorbar
cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
fig.colorbar(im, cax=cbar_ax, label="Wavelet Power")

plt.savefig("wavelet_analysis_all.png",
            dpi=300,
            bbox_inches='tight')

plt.show()

# ----------------------------------------------------------
# 6. CROSS WAVELET FUNCTION
# ----------------------------------------------------------

def compute_cross_wavelet(x, y):

    W1, scales, freq, coi, _, _ = wavelet.cwt(
        x, dt, dj=dj, s0=s0, J=J, wavelet=mother
    )

    W2, _, _, _, _, _ = wavelet.cwt(
        y, dt, dj=dj, s0=s0, J=J, wavelet=mother
    )

    # Cross wavelet transform
    W12 = W1 * np.conj(W2)

    # Cross wavelet power
    power = np.abs(W12)

    # Phase difference
    phase = np.angle(W12)

    # Period
    period = 1 / freq

    return power, phase, period, coi

# ----------------------------------------------------------
# 7. CROSS WAVELET FIGURE (3 SUBFIGURES)
# ----------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18,4))

cross_variables = [
    (rain, "Rainfall"),
    (temp, "Temperature"),
    (humidity, "Humidity")
]

for ax, (series, label) in zip(axes, cross_variables):

    power, phase, period, coi = compute_cross_wavelet(dengue, series)

    im = ax.contourf(time, period, power, 100, cmap='jet')

    ax.set_yscale('log')
    ax.set_yticks([4, 8, 16, 32, 64])
    ax.set_yticklabels([4, 8, 16, 32, 64])

    ax.set_ylim(1, 64)
    ax.invert_yaxis()

    ax.set_title(f"Dengue vs {label}", fontsize=12)

    # Axis labels
    ax.set_xlabel("Time (Weeks)", fontsize=10)
    ax.set_ylabel("Period (Weeks)", fontsize=10)

    ax.fill_between(time, coi, period.max(),
                    color='white', alpha=0.4)

    # Phase arrows
    step = 8

    ax.quiver(
        time[::step],
        period[::step],
        np.cos(phase[::step, ::step]),
        np.sin(phase[::step, ::step]),
        scale=40
    )

# Adjust layout
plt.tight_layout(rect=[0, 0, 0.92, 1])

# Right-side colorbar
cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
fig.colorbar(im, cax=cbar_ax,
             label="Cross Wavelet Power")

plt.savefig("cross_wavelet_all.png",
            dpi=300,
            bbox_inches='tight')

plt.show()
