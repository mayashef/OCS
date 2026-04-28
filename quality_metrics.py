"""
Quality metric computation functions for spike analysis.

Functions for computing waveform features, SNR, firing rate statistics,
continuous signal metrics, and artifact removal.
"""

import numpy as np
import pandas as pd
import scipy
import config

def extract_waveform_features(waveforms_array):
    """
    Extract morphological features from spike waveforms.

    Parameters
    ----------
    waveforms_array : np.ndarray, shape (n_spikes, n_samples)

    Returns
    -------
    dict with keys: mean_waveform, amplitude, peak_voltage, trough_voltage,
         peak_trough_ratio, spike_width, trough_idx, peak_idx,
         std_waveform, n_spikes, waveforms, ptp
    """
    n_spikes = waveforms_array.shape[0]
    if n_spikes == 0 or waveforms_array.size == 0:
        return {
            'mean_waveform': np.array([], dtype=float),
            'amplitude': np.nan,
            'peak_voltage': np.nan,
            'trough_voltage': np.nan,
            'peak_trough_ratio': np.nan,
            'spike_width': np.nan,
            'trough_idx': -1,
            'peak_idx': -1,
            'std_waveform': np.array([], dtype=float),
            'n_spikes': 0,
            'waveforms': waveforms_array,
            'ptp': np.nan,
        }

    mean_waveform = np.mean(waveforms_array, axis=0)
    std_waveform = np.std(waveforms_array, axis=0)

    trough_idx = np.argmin(mean_waveform)
    peak_idx = np.argmax(mean_waveform)
    trough_voltage = mean_waveform[trough_idx]
    peak_voltage = mean_waveform[peak_idx]
    amplitude = np.max(np.abs(mean_waveform))

    if trough_voltage == 0:
        peak_trough_ratio = 0
    else:
        peak_trough_ratio = peak_voltage / abs(trough_voltage)

    ptp = peak_voltage - trough_voltage
    spike_width = np.abs(peak_idx - trough_idx)

    return {
        'mean_waveform': mean_waveform,
        'amplitude': amplitude,
        'peak_voltage': peak_voltage,
        'trough_voltage': trough_voltage,
        'peak_trough_ratio': peak_trough_ratio,
        'spike_width': spike_width,
        'trough_idx': trough_idx,
        'peak_idx': peak_idx,
        'std_waveform': std_waveform,
        'n_spikes': waveforms_array.shape[0],
        'waveforms': waveforms_array,
        'ptp': ptp,
    }


def calculate_snr(waveforms_array, mean_waveform):
    """
    Calculate signal-to-noise ratio.
    SNR = peak abs of mean waveform / noise floor (MAD estimator).
    """
    if waveforms_array.shape[0] == 0 or mean_waveform.size == 0:
        return np.nan
    noise = np.mean(scipy.stats.median_abs_deviation(
        waveforms_array[:, 15:], scale="normal"
    ))
    signal = np.max(np.abs(mean_waveform))
    return signal / (noise + 1e-10)


def calculate_firing_stats(timestamps, fs=30000, t_start=None, t_end=None):
    """
    Calculate firing rate and interspike interval statistics.

    Parameters
    ----------
    timestamps : np.ndarray
        Spike timestamps in samples.
    fs : int
        Sampling rate (Hz).
    t_start, t_end : float or None
        Recording window in samples. If provided, firing_rate_batches spans the
        full window (zero-counts for empty bins) so all channels share the same
        bin grid. If None, falls back to first-to-last-spike per channel.

    Returns
    -------
    dict with keys: firing_rate, firing_rate_min, firing_rate_max,
         firing_rate_std, firing_rate_batches, n_spikes, isis
    """
    timestamps = np.asarray(timestamps)
    bin_size_sec = config.FR_SEGMENT_DURATION_SEC
    bin_size_samp = bin_size_sec * fs

    if t_start is not None and t_end is not None:
        n_bins = max(1, int(np.ceil((t_end - t_start) / bin_size_samp)))
        bin_edges = t_start + np.arange(n_bins + 1) * bin_size_samp
    elif len(timestamps) >= 2:
        total_samples = timestamps.max()
        n_bins = int(np.ceil(total_samples / bin_size_samp))
        bin_edges = np.arange(timestamps.min(), (n_bins + 1) * bin_size_samp, bin_size_samp)
    else:
        return {
            'firing_rate': 0,
            'firing_rate_min': 0,
            'firing_rate_max': 0,
            'firing_rate_std': 0,
            'n_spikes': len(timestamps),
            'isis': np.array([]),
            'firing_rate_batches': np.array([])
        }

    spike_counts, _ = np.histogram(timestamps, bins=bin_edges)
    fr_per_min = spike_counts / bin_size_sec
    isis = np.diff(timestamps) if len(timestamps) >= 2 else np.array([])

    return {
        'firing_rate': float(np.mean(fr_per_min)),
        'firing_rate_min': float(np.min(fr_per_min)),
        'firing_rate_max': float(np.max(fr_per_min)),
        'firing_rate_std': float(np.std(fr_per_min)),
        'firing_rate_batches': fr_per_min,
        'n_spikes': len(timestamps),
        'isis': isis
    }


def compute_continuous_metrics(data, fs):
    """
    Compute per-channel metrics from continuous (hi-res) data.

    Parameters
    ----------
    data : np.ndarray, shape (n_channels, n_samples)
    fs : float
        Sampling rate

    Returns
    -------
    pd.DataFrame with columns: rms_uv, snr_db, noise_std
    """
    rms = np.sqrt(np.mean(data ** 2, axis=1))
    noise_std = np.median(np.abs(data), axis=1) / 0.6745
    signal_std = np.std(data, axis=1)
    snr_db = 20 * np.log10((signal_std / (noise_std + 1e-9)) + 1e-9)

    return pd.DataFrame({
        'rms_uv': rms.round(2),
        'snr_db': snr_db.round(2),
        'noise_std': noise_std.round(2),
    })
