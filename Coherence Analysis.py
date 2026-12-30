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


time = np.arange(len(dengue))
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
# 4. WAVELET POWER
# ----------------------------------------------------------

def wavelet_power(series, label):

    W, scales, freq, coi, fft, fftfreqs = wavelet.cwt(
        series, dt, dj=dj, s0=s0, J=J, wavelet=mother
    )

    power = (np.abs(W))**2
    period = 1 / freq

    plt.figure(figsize=(12,6))
    plt.contourf(time, period, power, 100, cmap='jet')

    plt.yscale('log')
    plt.yticks([4, 8, 16, 32, 64], labels=[4, 8, 16, 32, 64])
    plt.ylim(1, 64)
    plt.gca().invert_yaxis()

    plt.colorbar(label="Wavelet Power")
    plt.xlabel("Time (Weeks)")
    plt.ylabel("Period (Weeks)")
    plt.title(f"Wavelet Power Spectrum: {label}")
    plt.fill_between(time, coi, period.max(), color='white', alpha=0.4)
    plt.show()

# Run WPS
wavelet_power(dengue, "Dengue Cases")

# ----------------------------------------------------------
# 5. CROSS WAVELET SUBPLOTS (3 FIGURES IN ONE ROW)
# ----------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(20,6))

variables = [
    (rain, "Rainfall"),
    (temp, "Temperature"),
    (humidity, "Humidity")
]

for ax, (series, label) in zip(axes, variables):

    # -----------------------------
    # Wavelet transforms
    # -----------------------------
    W1, scales, freq, coi, _, _ = wavelet.cwt(
        dengue, dt, dj=dj, s0=s0, J=J, wavelet=mother
    )

    W2, _, _, _, _, _ = wavelet.cwt(
        series, dt, dj=dj, s0=s0, J=J, wavelet=mother
    )

    # Cross wavelet
    W12 = W2 * np.conj(W1)

    power = np.abs(W12)
    phase = np.angle(W12)
    period = 1 / freq

    # -----------------------------
    # Wavelet Coherence
    # -----------------------------
    WTC, _, _, _, _ = wavelet.wct(
        dengue, series,
        dt,
        dj=dj,
        s0=s0,
        J=J,
        wavelet=mother,
        sig=False
    )

    # -----------------------------
    # Plot
    # -----------------------------
    im = ax.contourf(time, period, WTC, 100, cmap='jet')

    ax.set_yscale('log')

    ax.set_yticks([4, 8, 16, 32, 64])
    ax.set_yticklabels([4, 8, 16, 32, 64])

    ax.set_ylim(1, 64)
    ax.invert_yaxis()

    ax.set_title(f"Dengue vs {label}", fontsize=12)

    ax.set_xlabel("Time (Weeks)", fontsize=10)
    ax.set_ylabel("Period (Weeks)", fontsize=10)

    ax.fill_between(
        time,
        coi,
        period.max(),
        color='white',
        alpha=0.4
    )

    # -----------------------------
    # Phase arrows
    # -----------------------------
    step = 8

    ax.quiver(
        time[::step],
        period[::step],
        np.cos(phase[::step, ::step]),
        np.sin(phase[::step, ::step]),
        scale=40
    )

# ----------------------------------------------------------
# COMMON COLORBAR
# ----------------------------------------------------------

plt.tight_layout(rect=[0, 0, 0.92, 1])

cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])

fig.colorbar(
    im,
    cax=cbar_ax,
    label="Wavelet Coherence"
)

# ----------------------------------------------------------
# SAVE & SHOW
# ----------------------------------------------------------

plt.savefig(
    "cross_wavelet_subplot.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()
