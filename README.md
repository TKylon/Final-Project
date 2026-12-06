# Final-Project
Finding the Period of a Variable Star: Lomb-Scargle vs. FFT

## Overview

This project estimates the pulsation period of a variable star from unevenly sampled brightness data and compares two methods: the Lomb-Scargle periodogram (works directly on uneven data) and the FFT (needs interpolation onto a uniform grid). It runs on a synthetic RR Lyrae-like star with a known true period, and on a real TESS light curve of RR Lyrae (cached in data/). It also produces two animations and a noise/gap error study. interactive.py adds sliders for exploring the methods (optional, needs a display).

# Installation and Running

pip install -r requirements.txt
python project.py            # default case, offline, no input
python project.py --real     # one time: download and cache TESS data
python interactive.py        # optional slider explorer
python -m flake8 .
python -m mypy project.py

--real also needs pip install -r requirements-optional.txt (lightkurve) and internet. Commit the resulting data/rr_lyr_tess.npz.

## Parameters and Assumptions

Period search range 0.3 to 0.9 days (fundamental mode only; the first harmonic lies outside the range).
Reference period 0.56686776 d (RR Lyr, approximate literature value; RR Lyr also shows the Blazhko modulation, so TESS may differ slightly).
Synthetic star: sawtooth with 5 harmonics, 27-day baseline, 1500 random times, one 1.5-day gap, noise 0.01, amplitude 0.4. Seed fixed at 42.
FFT: linear interpolation onto a uniform grid, mean removed, zero padding factor 16. Interpolating across gaps adds artifacts.
Real data: normalized, NaNs removed, 5-sigma outliers clipped.

## Validation

main() prints two checks: (1) a noiseless sinusoid of known frequency (Lomb-Scargle error < 0.1 %, FFT within 1/baseline), and (2) injection and recovery of a known period in a noisy, gapped synthetic star (Lomb-Scargle < 0.1 %, FFT < 1 %). Add your own results table here.

# Outputs

All saved in figures/: synthetic_analysis.png, real_analysis.png (if cached data exist), pulsation.gif, period_scan.gif, error_study.png.

# Sources

VanderPlas, J. T. 2018, ApJS 236, 16 (Lomb-Scargle periodograms).

Astropy LombScargle documentation.

Lightkurve Collaboration 2018; NASA TESS data via MAST.

The International Variable Star Index
https://vsx.aavso.org/index.php?view=search.top