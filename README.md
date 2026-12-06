# Final-Project
Finding the Period of a Variable Star: Lomb-Scargle vs. FFT
Overview

This project estimates the pulsation period of a variable star from unevenly sampled brightness data and compares two methods: the Lomb-Scargle periodogram (works directly on uneven data) and the FFT (needs interpolation onto a uniform grid). It runs on a synthetic RR Lyrae-like star with a known true period, and on a real TESS light curve of RR Lyrae (cached in data/). It also produces two animations and a noise/gap error study. There is nothing interactive: every output is a PNG or a looping GIF.

# Installation and Running
pip install -r requirements.txt
python project.py            # default case, offline, no input
python project.py --real     # one time: download and cache TESS data
python -m flake8 .
python -m mypy project.py

## Using a different star

By default the script analyzes RR Lyr. To analyze another star, you give the script six pieces of information. Light curves come from MAST (the Mikulski Archive for Space Telescopes, https://mast.stsci.edu), NASA's archive of space-telescope data, through the Lightkurve package. The star must have been observed by TESS.

### What you need

| Part | Option | What to use |
|---|---|---|
| Download the data | **--real** | Include it the first time you run a new star. It downloads the light curve if it is not already cached |
| Star name | **--star "NAME"** | A name MAST recognizes (such as **"XZ Cyg"**) or a TIC ID (such as **"TIC 12345678"**) |
| Cache file | **--cache PATH** | A different file for each star, for example **data/xz_cyg_tess.npz**. If you reuse a name, the old star's data are loaded instead |
| Output folder | **--outdir FOLDER** | A different folder for each star, so figures are not overwritten |
| Reference period | **--period DAYS** | The star's catalogue period in days, used to compute the percent error. Look it up in the AAVSO International Variable Star Index (https://vsx.aavso.org) |
| Search window | **--pmin DAYS**, **--pmax DAYS** | The shortest and longest period to search. Use roughly half to double the expected period |

Before running, check that TESS observed the star:

```python
python -c 'import lightkurve as lk; print(lk.search_lightcurve("ZZ And", mission="TESS"))
```

If nothing is returned, choose another star.

### Example

This command analyzes XZ Cyg:

```bash
python project.py --real --star "XZ Cyg" --cache data/xz_cyg_tess.npz \
    --outdir figures_xz_cyg --period 0.4665 --pmin 0.3 --pmax 0.7
```

- **--star "XZ Cyg"** selects the star.
- **--cache data/xz_cyg_tess.npz** saves the downloaded light curve for later runs.
- **--outdir figures_xz_cyg** puts all figures and GIFs in their own folder.
- **--period 0.4665** is the reference period used for the percent error.
- **--pmin 0.3 --pmax 0.7** searches for periods between 0.3 and 0.7 days.

After the first run the data are cached, so you can repeat the analysis without internet by leaving out **--real**:

```bash
python project.py --star "XZ Cyg" --cache data/xz_cyg_tess.npz \
    --outdir figures_xz_cyg --period 0.4665 --pmin 0.3 --pmax 0.7
```

Running **python project.py** with no options still analyzes the synthetic star and the cached RR Lyr data.

# Parameters and Assumptions

Period search range 0.3 to 0.9 days (fundamental mode only; the first harmonic lies outside the range).
Reference period 0.56686776 d (RR Lyr, approximate literature value; RR Lyr also shows the Blazhko modulation, so TESS may differ slightly).
Synthetic star: sawtooth with 5 harmonics, 27-day baseline, 1500 random times, one 1.5-day gap, noise 0.01, amplitude 0.4. Seed fixed at 42.
FFT: linear interpolation onto a uniform grid, mean removed, zero padding factor 16. Interpolating across gaps adds artifacts.
Real data: normalized, NaNs removed, 5-sigma outliers clipped.

# Validation

main() prints two checks: (1) a noiseless sinusoid of known frequency (Lomb-Scargle error < 0.1 %, FFT within 1/baseline), and (2) injection and recovery of a known period in a noisy, gapped synthetic star (Lomb-Scargle < 0.1 %, FFT < 1 %). Add your own results table here.

# Outputs

All saved in figures/: synthetic_analysis.png, real_analysis.png (if cached data exist), pulsation.gif, period_scan.gif, error_study.png.

# Sources

VanderPlas, J. T. 2018, ApJS 236, 16 (Lomb-Scargle periodograms).

Astropy LombScargle documentation.

Lightkurve Collaboration 2018; NASA TESS data via MAST.

The International Variable Star Index
https://vsx.aavso.org/index.php?view=search.top