"""Variable star period finding: Lomb-Scargle versus FFT.

PH 306 final project. Estimates the pulsation period of a variable star
from unevenly sampled brightness data using the Lomb-Scargle periodogram
and the FFT (after interpolation onto a uniform grid). Works on real TESS
data (cached locally) and on synthetic RR Lyrae-like stars with a known
true period, so the methods can be validated quantitatively.

Run ``python project.py`` for the default case (offline, a few seconds to
about a minute). Run ``python project.py --real`` once to download and
cache the TESS light curve (needs lightkurve and internet). All outputs
are static PNG files or infinitely looping GIFs; nothing is interactive.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import (
    TYPE_CHECKING, Any, Optional, Sequence, Tuple, TypeAlias)

# The scientific packages are imported inside a guard so that this module
# can still be imported (for example by documentation or style checkers)
# in an environment without them. main() reports the problem clearly.
IMPORT_ERROR: Optional[ImportError] = None
try:
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.timeseries import LombScargle
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle
except ImportError as import_err:
    IMPORT_ERROR = import_err

if TYPE_CHECKING:
    from numpy.typing import NDArray

    Array: TypeAlias = NDArray[Any]

Gaps: TypeAlias = Sequence[Tuple[float, float]]

REFERENCE_PERIOD = 0.56686776  # days, approximate literature value (RR Lyr)
MIN_PERIOD = 0.3  # days, search range lower limit
MAX_PERIOD = 0.9  # days, search range upper limit
BASELINE = 27.0  # days, roughly one TESS sector
SEED = 42


def in_gaps(time: Array, gaps: Gaps) -> Array:
    """Flag observation times that fall inside observing gaps.

    Parameters
    ----------
    time : ndarray
        Observation times in days.
    gaps : sequence of (float, float)
        ``(start, end)`` of each gap in days.

    Returns
    -------
    ndarray of bool
        True where a time lies inside any gap.
    """
    if len(gaps) == 0:
        return np.zeros(time.shape, dtype=bool)
    edges = np.asarray(gaps, dtype=float)
    inside = (time[:, None] >= edges[:, 0]) & (time[:, None] < edges[:, 1])
    return np.any(inside, axis=1)


def center_gap(length: float, center: float = 0.5 * BASELINE) -> Gaps:
    """Build a single gap of a given length centered in the baseline.

    Parameters
    ----------
    length : float
        Gap length in days. Zero or negative means no gap.
    center : float, optional
        Gap center in days.

    Returns
    -------
    tuple of (float, float)
        Empty tuple if there is no gap, otherwise one ``(start, end)``.
    """
    if length <= 0.0:
        return ()
    return ((center - 0.5 * length, center + 0.5 * length),)


def pulsation_shape(phase: Array, n_harmonics: int = 5) -> Array:
    """Return an RR Lyrae-like sawtooth shape (fast rise, slow decline).

    Parameters
    ----------
    phase : ndarray
        Pulsation phase in cycles.
    n_harmonics : int, optional
        Number of Fourier harmonics in the truncated sawtooth.

    Returns
    -------
    ndarray
        Dimensionless shape, roughly between -1 and 1.
    """
    k = np.arange(1, n_harmonics + 1)
    terms = np.sin(2.0 * np.pi * phase[:, None] * k) / k
    return (2.0 / np.pi) * np.sum(terms, axis=1)


def make_synthetic_star(
    period: float = REFERENCE_PERIOD,
    amplitude: float = 0.4,
    noise: float = 0.01,
    n_obs: int = 1500,
    baseline: float = BASELINE,
    gaps: Gaps = ((13.0, 14.5),),
    seed: int = SEED,
) -> Tuple[Array, Array]:
    """Create an unevenly sampled synthetic variable star light curve.

    Parameters
    ----------
    period : float, optional
        True pulsation period in days.
    amplitude : float, optional
        Fractional peak-to-peak brightness amplitude.
    noise : float, optional
        Standard deviation of Gaussian measurement noise (fractional).
    n_obs : int, optional
        Number of random observation times drawn before gaps are cut.
    baseline : float, optional
        Length of the observing window in days.
    gaps : sequence of (float, float), optional
        Intervals with no observations.
    seed : int, optional
        Random seed, so results are reproducible.

    Returns
    -------
    time : ndarray
        Sorted observation times in days.
    flux : ndarray
        Normalized brightness (mean near 1).
    """
    rng = np.random.default_rng(seed)
    time = np.sort(rng.uniform(0.0, baseline, n_obs))
    time = time[~in_gaps(time, gaps)]
    phase = time / period
    flux = 1.0 + 0.5 * amplitude * pulsation_shape(phase)
    flux = flux + noise * rng.standard_normal(time.size)
    return time, flux


def load_real_star(
    target: str,
    cache: Path,
    mission: str = "TESS",
    download: bool = False,
) -> Optional[Tuple[Array, Array]]:
    """Load a real light curve from a local cache, or download it.

    Parameters
    ----------
    target : str
        Star name, for example ``"RR Lyr"``.
    cache : Path
        Relative path of the ``.npz`` cache file.
    mission : str, optional
        Mission name passed to lightkurve.
    download : bool, optional
        If True and no cache exists, download with lightkurve.

    Returns
    -------
    tuple of ndarray or None
        ``(time, flux)`` or None if no data are available.
    """
    if cache.exists():
        with np.load(cache) as data:
            return (np.asarray(data["time"], dtype=float),
                    np.asarray(data["flux"], dtype=float))
    if not download:
        return None
    try:
        import lightkurve as lk
        found = lk.search_lightcurve(target, mission=mission)
        curve = found[0].download()
        curve = curve.remove_nans().remove_outliers(sigma=5).normalize()
        time = np.asarray(curve.time.value, dtype=float)
        flux = np.asarray(curve.flux.value, dtype=float)
    except Exception as err:  # network or package problems
        print(f"Could not download {target}: {err}")
        return None
    good = np.isfinite(time) & np.isfinite(flux)
    time, index = np.unique(time[good], return_index=True)
    flux = flux[good][index]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, time=time, flux=flux)
    return time, flux


def lomb_scargle(
    time: Array,
    flux: Array,
    f_min: float,
    f_max: float,
    nterms: int = 1,
    samples_per_peak: int = 20,
) -> Tuple[float, Array, Array]:
    """Estimate the period with the Lomb-Scargle periodogram.

    Works directly on unevenly sampled data, no interpolation needed.

    Parameters
    ----------
    time : ndarray
        Observation times in days.
    flux : ndarray
        Brightness measurements.
    f_min, f_max : float
        Frequency search range in cycles per day.
    nterms : int, optional
        Number of Fourier terms in the model (1 is the classic method;
        more terms fit non-sinusoidal shapes like RR Lyrae).
    samples_per_peak : int, optional
        Frequency grid oversampling.

    Returns
    -------
    period : float
        Period of the highest peak in days.
    frequency : ndarray
        Frequency grid in cycles per day.
    power : ndarray
        Periodogram power.
    """
    model = LombScargle(time, flux, nterms=nterms)
    frequency, power = model.autopower(
        minimum_frequency=f_min,
        maximum_frequency=f_max,
        samples_per_peak=samples_per_peak,
    )
    best = frequency[np.argmax(power)]
    return float(1.0 / best), np.asarray(frequency), np.asarray(power)


def fft_spectrum(
    time: Array,
    flux: Array,
    f_min: float,
    f_max: float,
    pad: int = 16,
) -> Tuple[float, Array, Array]:
    """Estimate the period with an FFT of linearly interpolated data.

    The FFT needs evenly spaced samples, so the data are interpolated
    onto a uniform grid first. Gaps become straight lines, which adds
    spurious structure. Zero padding refines the frequency grid.

    Parameters
    ----------
    time : ndarray
        Observation times in days.
    flux : ndarray
        Brightness measurements.
    f_min, f_max : float
        Frequency search range in cycles per day.
    pad : int, optional
        Zero-padding factor.

    Returns
    -------
    period : float
        Period of the highest peak in days.
    frequency : ndarray
        Frequencies in the search range (cycles per day).
    amplitude : ndarray
        Normalized FFT amplitude.
    """
    n_grid = time.size
    uniform_time = np.linspace(time[0], time[-1], n_grid)
    uniform_flux = np.interp(uniform_time, time, flux)
    uniform_flux = uniform_flux - uniform_flux.mean()
    step = uniform_time[1] - uniform_time[0]
    n_fft = pad * n_grid
    amplitude = 2.0 * np.abs(np.fft.rfft(uniform_flux, n=n_fft)) / n_grid
    frequency = np.fft.rfftfreq(n_fft, d=step)
    keep = (frequency >= f_min) & (frequency <= f_max)
    frequency, amplitude = frequency[keep], amplitude[keep]
    best = frequency[np.argmax(amplitude)]
    return float(1.0 / best), frequency, amplitude


def fold(time: Array, period: float) -> Array:
    """Convert times to pulsation phase in [0, 1).

    Parameters
    ----------
    time : ndarray
        Observation times in days.
    period : float
        Trial period in days.

    Returns
    -------
    ndarray
        Phase in cycles.
    """
    return (time / period) % 1.0


def percent_error(estimate: float, reference: float) -> float:
    """Return the percentage error of an estimate.

    Parameters
    ----------
    estimate : float
        Measured value.
    reference : float
        Reference (true or published) value.

    Returns
    -------
    float
        ``100 * |estimate - reference| / reference``.
    """
    return 100.0 * abs(estimate - reference) / reference


def binned_profile(
    phase: Array, flux: Array, n_bins: int = 50
) -> Tuple[Array, Array]:
    """Average a folded light curve in phase bins.

    Parameters
    ----------
    phase : ndarray
        Phase in [0, 1).
    flux : ndarray
        Brightness measurements.
    n_bins : int, optional
        Number of phase bins.

    Returns
    -------
    centers : ndarray
        Bin centers in phase.
    profile : ndarray
        Mean brightness per bin (empty bins are interpolated).
    """
    index = np.minimum((phase * n_bins).astype(int), n_bins - 1)
    sums = np.bincount(index, weights=flux, minlength=n_bins)
    counts = np.bincount(index, minlength=n_bins)
    centers = (np.arange(n_bins) + 0.5) / n_bins
    good = counts > 0
    profile = np.interp(
        centers, centers[good], sums[good] / counts[good], period=1.0
    )
    return centers, profile


def verify() -> bool:
    """Run quantitative verification checks and print the results.

    Check 1 (analytic limit): a noiseless, evenly sampled sinusoid of known
    frequency must be recovered by both methods (Lomb-Scargle to 0.1 %,
    FFT to within one frequency resolution element, 1 / baseline).

    Check 2 (injection and recovery): a synthetic gapped, noisy star with a
    known period must be recovered by Lomb-Scargle to 0.1 % and by the FFT
    to 1 %.

    Returns
    -------
    bool
        True if every check passes.
    """
    f_min, f_max = 1.0 / MAX_PERIOD, 1.0 / MIN_PERIOD
    f_true = 1.8
    time = np.linspace(0.0, BASELINE, 2700, endpoint=False)
    flux = np.sin(2.0 * np.pi * f_true * time)
    p_ls, _, _ = lomb_scargle(time, flux, f_min, f_max)
    p_fft, _, _ = fft_spectrum(time, flux, f_min, f_max)
    err_ls = percent_error(p_ls, 1.0 / f_true)
    df_fft = abs(1.0 / p_fft - f_true)
    ok1 = err_ls < 0.1 and df_fft < 1.0 / BASELINE
    print(f"[{'PASS' if ok1 else 'FAIL'}] Pure sinusoid: LS error "
          f"{err_ls:.4f} %, FFT frequency offset {df_fft:.4f} cycles/day "
          f"(resolution {1.0 / BASELINE:.4f})")

    time, flux = make_synthetic_star(noise=0.02)
    p_ls, _, _ = lomb_scargle(time, flux, f_min, f_max)
    p_fft, _, _ = fft_spectrum(time, flux, f_min, f_max)
    err_ls = percent_error(p_ls, REFERENCE_PERIOD)
    err_fft = percent_error(p_fft, REFERENCE_PERIOD)
    ok2 = err_ls < 0.1 and err_fft < 1.0
    print(f"[{'PASS' if ok2 else 'FAIL'}] Injection/recovery: LS error "
          f"{err_ls:.4f} %, FFT error {err_fft:.4f} %")
    return bool(ok1 and ok2)


def plot_analysis(
    name: str,
    time: Array,
    flux: Array,
    results: Tuple[Tuple[float, Array, Array], Tuple[float, Array, Array]],
    reference: float,
    path: Path,
) -> None:
    """Save a four-panel figure comparing both methods.

    Parameters
    ----------
    name : str
        Star label for titles.
    time, flux : ndarray
        The light curve.
    results : tuple
        ``(lomb_scargle_output, fft_output)`` from the two methods.
    reference : float
        Reference period in days.
    path : Path
        Output image path.
    """
    (p_ls, f_ls, pow_ls), (p_fft, f_fft, amp_fft) = results
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(time, flux, ".", markersize=2)
    axes[0, 0].set(xlabel="Time (days)", ylabel="Normalized brightness",
                   title=f"{name}: light curve")
    axes[0, 1].plot(fold(time, p_ls), flux, ".", markersize=2)
    axes[0, 1].set(xlabel="Phase", ylabel="Normalized brightness",
                   title=f"Folded at Lomb-Scargle period {p_ls:.5f} d")
    axes[1, 0].plot(f_ls, pow_ls)
    axes[1, 0].axvline(1.0 / reference, ls="--", color="k",
                       label="reference")
    axes[1, 0].set(xlabel="Frequency (cycles/day)", ylabel="Power",
                   title="Lomb-Scargle periodogram")
    axes[1, 1].plot(f_fft, amp_fft)
    axes[1, 1].axvline(1.0 / reference, ls="--", color="k",
                       label="reference")
    axes[1, 1].set(xlabel="Frequency (cycles/day)", ylabel="Amplitude",
                   title="FFT spectrum (interpolated data)")
    for ax in (axes[1, 0], axes[1, 1]):
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze_star(
    name: str,
    time: Array,
    flux: Array,
    reference: float,
    path: Path,
    f_min: float = 1.0 / MAX_PERIOD,
    f_max: float = 1.0 / MIN_PERIOD
) -> None:
    """Estimate the period with both methods, print a table, save a plot.

    Parameters
    ----------
    name : str
        Star label.
    time, flux : ndarray
        The light curve.
    reference : float
        Reference period in days.
    path : Path
        Output image path.
    """
    ls_out = lomb_scargle(time, flux, f_min, f_max)
    fft_out = fft_spectrum(time, flux, f_min, f_max)
    print(f"{name}: {time.size} observations")
    print(f"{'Method':<22}{'Period (d)':<16}{'Error (%)':<10}")
    print(f"{'Reference':<22}{reference:<16.8f}{0.0:<10.4f}")
    for label, out in (("Lomb-Scargle", ls_out), ("FFT", fft_out)):
        err = percent_error(out[0], reference)
        print(f"{label:<22}{out[0]:<16.8f}{err:<10.4f}")
    plot_analysis(name, time, flux, (ls_out, fft_out), reference, path)


def error_study(
    noise_levels: Array,
    gap_lengths: Array,
    n_trials: int = 8,
    seed: int = SEED,
) -> Tuple[Array, Array]:
    """Median period error versus noise and gap length for both methods.

    Parameters
    ----------
    noise_levels : ndarray
        Fractional noise standard deviations to test.
    gap_lengths : ndarray
        Gap lengths in days to test.
    n_trials : int, optional
        Random realizations per grid cell.
    seed : int, optional
        Random seed.

    Returns
    -------
    ls_error, fft_error : ndarray
        Median percentage errors, shape ``(n_gaps, n_noise)``.
    """
    f_min, f_max = 1.0 / MAX_PERIOD, 1.0 / MIN_PERIOD
    rng = np.random.default_rng(seed)
    ls_error = np.zeros((len(gap_lengths), len(noise_levels)))
    fft_error = np.zeros_like(ls_error)
    for i, gap in enumerate(gap_lengths):
        for j, noise in enumerate(noise_levels):
            seeds = rng.integers(0, 2**31 - 1, n_trials)
            ls_trials = np.zeros(n_trials)
            fft_trials = np.zeros(n_trials)
            for k, trial_seed in enumerate(seeds):
                time, flux = make_synthetic_star(
                    noise=float(noise), gaps=center_gap(float(gap)),
                    seed=int(trial_seed))
                p_ls, _, _ = lomb_scargle(time, flux, f_min, f_max)
                p_fft, _, _ = fft_spectrum(time, flux, f_min, f_max)
                ls_trials[k] = percent_error(p_ls, REFERENCE_PERIOD)
                fft_trials[k] = percent_error(p_fft, REFERENCE_PERIOD)
            ls_error[i, j] = np.median(ls_trials)
            fft_error[i, j] = np.median(fft_trials)
    return ls_error, fft_error


def plot_error_study(
    noise_levels: Array,
    gap_lengths: Array,
    errors: Tuple[Array, Array],
    path: Path,
) -> None:
    """Save heat maps of period error versus noise and gap length.

    Parameters
    ----------
    noise_levels, gap_lengths : ndarray
        Axis values used in :func:`error_study`.
    errors : tuple of ndarray
        ``(ls_error, fft_error)``.
    path : Path
        Output image path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, err, title in zip(axes, errors, ("Lomb-Scargle", "FFT")):
        image = ax.imshow(err, origin="lower", aspect="auto")
        ax.set_xticks(range(len(noise_levels)))
        ax.set_xticklabels([f"{v:.2f}" for v in noise_levels])
        ax.set_yticks(range(len(gap_lengths)))
        ax.set_yticklabels([f"{v:.1f}" for v in gap_lengths])
        ax.set(xlabel="Noise (fractional sigma)", ylabel="Gap length (d)",
               title=f"{title}: median period error (%)")
        fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def animate_pulsation(
    time: Array,
    flux: Array,
    period: float,
    path: Path,
    n_frames: int = 60,
) -> None:
    """Save a GIF of a pulsating star beside its folded light curve.

    The disk brightness and size follow the phase-binned light curve. The
    size change is illustrative, not a physical radius model.

    Parameters
    ----------
    time, flux : ndarray
        The light curve.
    period : float
        Period used to fold the data, in days.
    path : Path
        Output GIF path.
    n_frames : int, optional
        Number of frames (one pulsation cycle).
    """
    phase = fold(time, period)
    centers, profile = binned_profile(phase, flux)
    frame_phase = np.linspace(0.0, 1.0, n_frames, endpoint=False)
    frame_flux = np.interp(frame_phase, centers, profile, period=1.0)
    low, high = profile.min(), profile.max()
    cmap = plt.get_cmap("YlOrRd")

    fig, (ax_star, ax_curve) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax_star.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), aspect="equal")
    ax_star.axis("off")
    disk = Circle((0.0, 0.0), 1.0)
    ax_star.add_patch(disk)
    ax_curve.plot(phase, flux, ".", markersize=2, alpha=0.3)
    ax_curve.plot(centers, profile, "k-")
    (marker,) = ax_curve.plot([], [], "ro", markersize=9)
    ax_curve.set(xlabel="Phase", ylabel="Normalized brightness",
                 title=f"P = {period:.5f} d")

    def update(i: int) -> Tuple[Any, ...]:
        """Move the marker and recolor the star for one frame.

        Parameters
        ----------
        i : int
            Frame index.

        Returns
        -------
        tuple
            The artists that changed.
        """
        level = (frame_flux[i] - low) / (high - low)
        disk.set_radius(0.7 + 0.3 * level)
        disk.set_facecolor(cmap(level))
        marker.set_data([frame_phase[i]], [frame_flux[i]])
        return disk, marker

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=15), dpi=80)
    plt.close(fig)


def animate_period_scan(
    time: Array,
    flux: Array,
    f_min: float,
    f_max: float,
    path: Path,
    n_frames: int = 90,
    span: float = 0.02,
) -> None:
    """Save a GIF that sweeps a trial period through the best period.

    The top panel shows the data folded at the trial period (it sharpens
    into a clean curve at the true period) and the bottom panel shows a
    cursor riding on the Lomb-Scargle periodogram.

    Parameters
    ----------
    time, flux : ndarray
        The light curve.
    f_min, f_max : float
        Frequency search range in cycles per day.
    path : Path
        Output GIF path.
    n_frames : int, optional
        Number of frames.
    span : float, optional
        Fractional half-width of the swept period range.
    """
    best, freq, power = lomb_scargle(time, flux, f_min, f_max)
    trial = best * np.linspace(1.0 - span, 1.0 + span, n_frames)
    power_trial = np.interp(1.0 / trial, freq, power)

    fig, (ax_fold, ax_ls) = plt.subplots(2, 1, figsize=(8, 7))
    points = ax_fold.scatter(fold(time, trial[0]), flux, s=3)
    ax_fold.set(xlim=(0, 1), xlabel="Phase",
                ylabel="Normalized brightness")
    ax_ls.plot(1.0 / freq, power)
    (cursor,) = ax_ls.plot([], [], "ro", markersize=9)
    ax_ls.set(xlim=(best * (1 - 5 * span), best * (1 + 5 * span)),
              xlabel="Trial period (days)", ylabel="LS power")

    def update(i: int) -> Tuple[Any, ...]:
        """Refold the data at one trial period and move the cursor.

        Parameters
        ----------
        i : int
            Frame index (index into the trial periods).

        Returns
        -------
        tuple
            The artists that changed.
        """
        points.set_offsets(np.column_stack((fold(time, trial[i]), flux)))
        cursor.set_data([trial[i]], [power_trial[i]])
        ax_fold.set_title(f"Trial period = {trial[i]:.5f} d")
        return points, cursor

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=15), dpi=80)
    plt.close(fig)


def animate_parameter_sweep(path: Path, n_frames: int = 40) -> None:
    """Save a GIF in which noise and gap length increase frame by frame.

    Replaces interactive sliders: each frame regenerates the synthetic
    star with more noise and a longer gap, then reruns both methods, so
    you can watch the Lomb-Scargle and FFT peaks degrade.

    Parameters
    ----------
    path : Path
        Output GIF path.
    n_frames : int, optional
        Number of frames.
    """
    f_min, f_max = 1.0 / MAX_PERIOD, 1.0 / MIN_PERIOD
    noise = np.linspace(0.0, 0.25, n_frames)
    gap = np.linspace(0.0, 12.0, n_frames)
    fig = plt.figure(figsize=(10, 7))
    grid = fig.add_gridspec(2, 2)
    ax_lc = fig.add_subplot(grid[0, :])
    ax_ls = fig.add_subplot(grid[1, 0])
    ax_fft = fig.add_subplot(grid[1, 1])

    def update(i: int) -> Tuple[Any, ...]:
        """Regenerate the star for one frame and redraw all panels.

        Parameters
        ----------
        i : int
            Frame index (index into the noise and gap sweeps).

        Returns
        -------
        tuple
            Empty tuple; the axes are redrawn in place.
        """
        time, flux = make_synthetic_star(
            noise=float(noise[i]), gaps=center_gap(float(gap[i])))
        p_ls, f_ls, pow_ls = lomb_scargle(time, flux, f_min, f_max)
        p_fft, f_fft, amp_fft = fft_spectrum(time, flux, f_min, f_max)
        for ax in (ax_lc, ax_ls, ax_fft):
            ax.cla()
        ax_lc.plot(time, flux, ".", markersize=2)
        ax_lc.set(xlim=(0, BASELINE), ylim=(0.0, 2.0),
                  xlabel="Time (days)", ylabel="Brightness")
        ax_ls.plot(f_ls, pow_ls)
        ax_ls.axvline(1.0 / REFERENCE_PERIOD, ls="--", color="k")
        ax_ls.set(ylim=(0.0, 1.0), xlabel="Frequency (cycles/day)",
                  title="Lomb-Scargle")
        ax_fft.plot(f_fft, amp_fft)
        ax_fft.axvline(1.0 / REFERENCE_PERIOD, ls="--", color="k")
        ax_fft.set(ylim=(0.0, 0.2), xlabel="Frequency (cycles/day)",
                   title="FFT")
        fig.suptitle(
            f"noise {noise[i]:.2f}, gap {gap[i]:.1f} d | "
            f"LS error {percent_error(p_ls, REFERENCE_PERIOD):.3f} % | "
            f"FFT error {percent_error(p_fft, REFERENCE_PERIOD):.3f} %")
        return ()

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=8), dpi=80)
    plt.close(fig)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line options.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true",
                        help="download the TESS light curve if not cached")
    parser.add_argument("--star", default="RR Lyr", help="target name")
    parser.add_argument("--cache", default="data/rr_lyr_tess.npz",
                        help="relative path of cached light curve")
    parser.add_argument("--outdir", default="figures",
                        help="relative output directory")
    parser.add_argument("--period", type=float, default=REFERENCE_PERIOD,
                        help="reference period in days")
    parser.add_argument("--pmin", type=float, default=MIN_PERIOD,
                        help="shortest period to search (days)")
    parser.add_argument("--pmax", type=float, default=MAX_PERIOD,
                        help="longest period to search (days)")
    # parse_known_args ignores extra flags, such as the ones Jupyter adds
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the default case end to end.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments.

    Returns
    -------
    int
        0 if all verification checks pass, otherwise 1.
    """
    if IMPORT_ERROR is not None:
        print(f"Missing package ({IMPORT_ERROR}). "
              "Run: pip install -r requirements.txt")
        return 1
    args = parse_args(argv)
    plt.switch_backend("Agg")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    f_min, f_max = 1.0 / args.pmax, 1.0 / args.pmin

    print("=== Verification checks ===")
    passed = verify()

    print("\n=== Synthetic RR Lyrae-like star ===")
    time, flux = make_synthetic_star()
     analyze_star(
        f"{args.star} (TESS)", time, flux, args.period,
        outdir / "real_analysis.png", f_min, f_max
    )

    real = load_real_star(args.star, Path(args.cache), download=args.real)
    if real is None:
        print("\nNo cached real data; animations use the synthetic star.")
    else:
        print(f"\n=== Real data: {args.star} (TESS) ===")
        time, flux = real
        analyze_star(f"{args.star} (TESS)", time, flux, REFERENCE_PERIOD,
                     outdir / "real_analysis.png")

    print("\nMaking animations...")
    best, _, _ = lomb_scargle(time, flux, f_min, f_max)
    animate_pulsation(time, flux, best, outdir / "pulsation.gif")
    animate_period_scan(time, flux, f_min, f_max,
                        outdir / "period_scan.gif")

    animate_parameter_sweep(outdir / "parameter_sweep.gif")

    print("Running noise and gap study...")
    noise_levels = np.array([0.01, 0.05, 0.1, 0.2])
    gap_lengths = np.array([0.0, 2.0, 5.0, 10.0])
    errors = error_study(noise_levels, gap_lengths)
    plot_error_study(noise_levels, gap_lengths, errors,
                     outdir / "error_study.png")
    print(f"Figures saved to {outdir}/")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
