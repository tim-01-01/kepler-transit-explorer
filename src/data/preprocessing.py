import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

N_MEASUREMENTS = 3197
TREND_SIGMA = 32
DIP_WINDOWS = (5, 15, 45)
PERIODIC_WINDOWS = (5, 15)
MIN_LAG = 30
MAX_LAG = N_MEASUREMENTS // 3
DIP_BATCH_SIZE = 128


def _recurring_dip_features(smoothed, window):
    background = uniform_filter1d(smoothed, size=4 * window + 1, axis=1, mode="reflect")
    median = np.median(smoothed, axis=1, keepdims=True)
    depth = np.maximum(np.minimum(background, median) - smoothed, 0)
    cutoff = np.maximum(np.quantile(depth, 0.90, axis=1, keepdims=True), 1e-9)
    dips = np.maximum(depth - cutoff, 0)
    dips -= dips.mean(axis=1, keepdims=True)

    # Zero padding gives linear autocorrelation without circular wraparound.
    fft_size = next_fast_len(2 * dips.shape[1] - 1, real=True)
    spectrum = rfft(dips, n=fft_size, axis=1)
    correlation = irfft(np.abs(spectrum) ** 2, n=fft_size, axis=1)[:, : 2 * MAX_LAG + 1]
    energy = correlation[:, :1].copy()
    np.divide(correlation, energy, out=correlation, where=energy > 0)

    lags = np.arange(MIN_LAG, MAX_LAG + 1)
    peaks = correlation[:, lags]
    is_peak = (peaks > correlation[:, lags - 1]) & (peaks >= correlation[:, lags + 1])
    repeated = np.minimum(peaks, correlation[:, 2 * lags])
    strength = np.where(is_peak, repeated, 0)
    best_lag = lags[strength.argmax(axis=1)]
    rows = np.arange(len(smoothed))
    found = strength.max(axis=1) > 0
    return np.column_stack(
        (
            np.where(found, best_lag, 0),
            np.where(found, correlation[rows, best_lag], 0),
            np.where(found, correlation[rows, 2 * best_lag], 0),
        )
    )


def extract_curve_features(curves, *, detrend=False, periodic=False):
    """Extract the same light-curve features with either preprocessing variant."""
    curves = np.asarray(curves, dtype=np.float64)
    if curves.ndim != 2 or curves.shape[1] != N_MEASUREMENTS or len(curves) == 0:
        raise ValueError(
            f"Expected one or more curves with {N_MEASUREMENTS} measurements."
        )
    if not np.isfinite(curves).all():
        raise ValueError("Measurements must be finite.")

    # Power-of-two scaling keeps the variance calculation in range.
    _, exponent = np.frexp(np.abs(curves).max(axis=1, keepdims=True))
    signal = np.ldexp(curves, -exponent)
    signal -= signal[:, :1]
    if detrend:
        signal -= gaussian_filter1d(signal, sigma=TREND_SIGMA, axis=1, mode="reflect")

    signal -= signal.mean(axis=1, keepdims=True)
    scale = signal.std(axis=1, keepdims=True)
    scale[scale == 0] = 1
    signal /= scale

    features = [
        *np.quantile(signal, [0.01, 0.05, 0.95, 0.99], axis=1),
        signal.min(axis=1),
        signal.max(axis=1),
        np.abs(np.diff(signal, axis=1)).mean(axis=1),
    ]
    periodic_features = []
    for window in DIP_WINDOWS:
        smoothed = uniform_filter1d(signal, size=window, axis=1, mode="reflect")
        features.extend([smoothed.min(axis=1), smoothed.max(axis=1)])
        if periodic and window in PERIODIC_WINDOWS:
            periodic_features.append(
                np.vstack(
                    [
                        _recurring_dip_features(
                            smoothed[start : start + DIP_BATCH_SIZE], window
                        )
                        for start in range(0, len(smoothed), DIP_BATCH_SIZE)
                    ]
                )
            )

    return np.column_stack([*features, *periodic_features])
