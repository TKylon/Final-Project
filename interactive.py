"""Interactive explorer: sliders for a synthetic variable star.

Run ``python interactive.py`` on a machine with a display (not part of the
graded ``project.py`` run). Drag the sliders to change the true period,
amplitude, noise, number of observations, gap length, and the number of
Lomb-Scargle Fourier terms, and watch both methods respond.
"""
from __future__ import annotations

from typing import Any, Dict

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from project import (
    MAX_PERIOD,
    MIN_PERIOD,
    REFERENCE_PERIOD,
    center_gap,
    fft_spectrum,
    fold,
    lomb_scargle,
    make_synthetic_star,
    percent_error,
)


def main() -> None:
    """Build the figure with sliders and start the interactive loop."""
    f_min, f_max = 1.0 / MAX_PERIOD, 1.0 / MIN_PERIOD
    fig = plt.figure(figsize=(12, 9))
    grid = fig.add_gridspec(2, 2, left=0.07, right=0.97, top=0.92,
                            bottom=0.38, hspace=0.4, wspace=0.25)
    ax_lc = fig.add_subplot(grid[0, 0])
    ax_fold = fig.add_subplot(grid[0, 1])
    ax_ls = fig.add_subplot(grid[1, 0])
    ax_fft = fig.add_subplot(grid[1, 1])

    specs = [
        ("period", "True period (d)", 0.3, 0.9, REFERENCE_PERIOD, None),
        ("amplitude", "Amplitude", 0.05, 1.0, 0.4, None),
        ("noise", "Noise (sigma)", 0.0, 0.3, 0.02, None),
        ("n_obs", "Observations", 200, 5000, 1500, 100),
        ("gap", "Gap length (d)", 0.0, 12.0, 1.5, None),
        ("nterms", "LS Fourier terms", 1, 5, 1, 1),
    ]
    sliders: Dict[str, Slider] = {}
    for row, (key, label, low, high, start, step) in enumerate(specs):
        ax_slider = fig.add_axes((0.2, 0.28 - 0.045 * row, 0.65, 0.03))
        sliders[key] = Slider(ax_slider, label, low, high,
                              valinit=start, valstep=step)

    def update(_: Any) -> None:
        """Regenerate the star, rerun both methods, and redraw."""
        period = sliders["period"].val
        time, flux = make_synthetic_star(
            period=period,
            amplitude=sliders["amplitude"].val,
            noise=sliders["noise"].val,
            n_obs=int(sliders["n_obs"].val),
            gaps=center_gap(sliders["gap"].val),
        )
        p_ls, f_ls, pow_ls = lomb_scargle(
            time, flux, f_min, f_max, nterms=int(sliders["nterms"].val))
        p_fft, f_fft, amp_fft = fft_spectrum(time, flux, f_min, f_max)
        for ax in (ax_lc, ax_fold, ax_ls, ax_fft):
            ax.cla()
        ax_lc.plot(time, flux, ".", markersize=2)
        ax_lc.set(xlabel="Time (d)", title="Light curve")
        ax_fold.plot(fold(time, p_ls), flux, ".", markersize=2)
        ax_fold.set(xlabel="Phase", title="Folded at LS period")
        ax_ls.plot(f_ls, pow_ls)
        ax_ls.axvline(1.0 / period, ls="--", color="k")
        ax_ls.set(xlabel="Frequency (cycles/d)", title="Lomb-Scargle")
        ax_fft.plot(f_fft, amp_fft)
        ax_fft.axvline(1.0 / period, ls="--", color="k")
        ax_fft.set(xlabel="Frequency (cycles/d)", title="FFT")
        fig.suptitle(
            f"true {period:.5f} d | LS {p_ls:.5f} d "
            f"({percent_error(p_ls, period):.3f} %) | FFT {p_fft:.5f} d "
            f"({percent_error(p_fft, period):.3f} %)")
        fig.canvas.draw_idle()

    for slider in sliders.values():
        slider.on_changed(update)
    update(None)
    plt.show()


if __name__ == "__main__":
    main()
