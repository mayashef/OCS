"""
PSTH and SBP computation functions for BCI channel quality assessment.
"""

import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import uniform_filter1d

import config


def compute_valence_psths(
    spikes_df,
    events_df,
    spike_col='timestamps',
    cs_col='cs',
    valence_col='valence',
    t_pre=1.0,
    t_post=2.0,
    bin_size=0.01,
    smooth_win=0.05,
):
    """
    Compute per-channel PSTH aligned to CS, grouped by valence.

    Parameters
    ----------
    spikes_df : pd.DataFrame
        One row per channel, column `spike_col` contains spike timestamp arrays.
    events_df : pd.DataFrame
        One row per trial, with CS time and valence columns.
    spike_col : str
        Column name in spikes_df for spike timestamps.
    cs_col : str
        Column name in events_df for CS timestamps.
    valence_col : str
        Column name in events_df for trial valence.
    t_pre, t_post : float
        Window around CS (in same units as timestamps, typically samples).
    bin_size : float
        Bin width (same units as timestamps).
    smooth_win : float
        Smoothing window width (same units).

    Returns
    -------
    t : 1D array of bin centers
    psth_mean : dict[valence] -> array (n_channels, n_bins)
    psth_sem : dict[valence] -> array (n_channels, n_bins)
    t_stats : pd.DataFrame with t-test results per channel
    """
    edges = np.arange(-t_pre, t_post + bin_size, bin_size)
    centers = edges[:-1] + bin_size / 2.0
    n_bins = len(centers)

    valences = sorted(events_df[valence_col].unique())

    n_channels = len(spikes_df)
    psth_mean = {v: np.zeros((n_channels, n_bins), dtype=float) for v in valences}
    psth_sem = {v: np.zeros((n_channels, n_bins), dtype=float) for v in valences}
    t_vals = {v: np.zeros(n_channels, dtype=float) for v in valences}
    p_vals = {v: np.zeros(n_channels, dtype=float) for v in valences}

    cs_times = np.asarray(events_df[cs_col].values, dtype=float)
    trial_valence = np.asarray(events_df[valence_col].values)
    t_app_av, p_app_av = [], []

    for ch_idx, row in spikes_df.iterrows():
        spike_times = np.asarray(row[spike_col], dtype=float)
        app_av_ch = {}

        for v in valences:
            trial_mask = (trial_valence == v)
            if not np.any(trial_mask):
                psth_mean[v][ch_idx, :] = np.nan
                psth_sem[v][ch_idx, :] = np.nan
                continue

            cs_v = cs_times[trial_mask]
            n_trials = len(cs_v)

            hists = np.zeros((n_trials, n_bins), dtype=float)

            for i, cs in enumerate(cs_v):
                t_rel = spike_times - cs
                mask = (t_rel >= -t_pre) & (t_rel <= t_post)
                t_rel_win = t_rel[mask]
                counts, _ = np.histogram(t_rel_win, bins=edges)
                hists[i, :] = counts

            rates = hists / bin_size

            mean = rates.mean(axis=0)
            std = rates.std(axis=0, ddof=1) if n_trials > 1 else np.zeros_like(mean)
            sem = std / np.sqrt(n_trials) if n_trials > 1 else np.zeros_like(mean)
            base = rates[:, :int(1 / (bin_size / config.FS))].mean(axis=1)
            sig = rates[:, int(1 / (bin_size / config.FS)):int(2 / (bin_size / config.FS))].mean(axis=1)
            t_val, p_val = scipy.stats.ttest_rel(base, sig)
            if v in [1, -1]:
                app_av_ch[v] = sig

            if smooth_win and smooth_win > 0:
                win_bins = max(1, int(round(smooth_win / bin_size)))
                if win_bins > 1:
                    mean = uniform_filter1d(mean, size=win_bins, mode='nearest')
                    sem = uniform_filter1d(sem, size=win_bins, mode='nearest')

            psth_mean[v][ch_idx, :] = mean * config.FS
            psth_sem[v][ch_idx, :] = sem * config.FS
            t_vals[v][ch_idx] = t_val
            p_vals[v][ch_idx] = p_val

        t_app_av_temp, p_app_av_temp = scipy.stats.ttest_ind(
            app_av_ch.get(-1, np.array([])),
            app_av_ch.get(1, np.array([]))
        )
        t_app_av.append(t_app_av_temp)
        p_app_av.append(p_app_av_temp)

    t_stats = pd.DataFrame({
        't_app': t_vals.get(1, np.zeros(n_channels)),
        'p_app': p_vals.get(1, np.zeros(n_channels)),
        't_av': t_vals.get(-1, np.zeros(n_channels)),
        'p_av': p_vals.get(-1, np.zeros(n_channels)),
        't_app_av': t_app_av,
        'p_app_av': p_app_av
    })
    return centers, psth_mean, psth_sem, t_stats


def compute_valence_psths_sbp(
    sbp,
    events_df,
    fs=2000.0,
    cs_col='cs',
    valence_col='valence',
    t_pre=1.0,
    t_post=2.0,
    bin_size=0.01,
    smooth_win=0.05,
    cs_in_samples=False
):
    """
    Compute per-channel SBP PSTH from continuous spike-band-power data.

    Parameters
    ----------
    sbp : np.ndarray, shape (n_channels, n_samples)
        Absolute value of bandpassed continuous data.
    events_df : pd.DataFrame
        Trial events with CS time and valence.
    fs : float
        SBP sampling rate (Hz).
    cs_col, valence_col : str
        Column names in events_df.
    t_pre, t_post : float
        Window in seconds.
    bin_size : float
        Bin width in seconds.
    smooth_win : float
        Smoothing window in seconds.
    cs_in_samples : bool
        If True, CS values are already in samples.

    Returns
    -------
    t : 1D array of bin centers (seconds)
    psth_mean : dict[valence] -> (n_channels, n_bins)
    psth_sem : dict[valence] -> (n_channels, n_bins)
    t_stats : pd.DataFrame
    """
    n_ch, n_samples = sbp.shape

    win_samples = int(round((t_pre + t_post) * fs))
    samples_per_bin = max(1, int(round(bin_size * fs)))
    win_samples_trim = (win_samples // samples_per_bin) * samples_per_bin
    n_bins = win_samples_trim // samples_per_bin

    t_edges = np.arange(-t_pre, -t_pre + win_samples_trim / fs + 1e-9, samples_per_bin / fs)
    t_centers = t_edges[:-1] + (samples_per_bin / fs) / 2.0

    valences = sorted(events_df[valence_col].unique())
    psth_mean = {v: np.full((n_ch, n_bins), np.nan, dtype=float) for v in valences}
    psth_sem = {v: np.full((n_ch, n_bins), np.nan, dtype=float) for v in valences}
    t_vals = {v: np.full(n_ch, np.nan, dtype=float) for v in valences}
    p_vals = {v: np.full(n_ch, np.nan, dtype=float) for v in valences}
    t_app_av = []
    p_app_av = []

    cs_vals = events_df[cs_col].to_numpy(dtype=float) / config.FS
    if not cs_in_samples:
        cs_samples = (cs_vals * fs).astype(int)
    else:
        cs_samples = cs_vals.astype(int)

    trial_valence = events_df[valence_col].to_numpy()

    for ch in range(n_ch):
        signal = sbp[ch]
        app_av_ch = {1: [], -1: []}

        for v in valences:
            mask_v = (trial_valence == v)
            if not np.any(mask_v):
                continue

            cs_v = cs_samples[mask_v]
            snippets = []

            for cs in cs_v:
                start = int(cs - t_pre * fs)
                end = int(cs + t_post * fs)

                if start < 0 or end > n_samples:
                    continue

                snippet = signal[start:end][:win_samples_trim]
                snippet_binned = snippet.reshape(n_bins, samples_per_bin).mean(axis=1)
                snippets.append(snippet_binned)

            if len(snippets) == 0:
                continue

            snippets = np.vstack(snippets)
            mean = snippets.mean(axis=0)
            std = snippets.std(axis=0, ddof=1) if snippets.shape[0] > 1 else np.zeros_like(mean)
            sem = std / np.sqrt(snippets.shape[0]) if snippets.shape[0] > 1 else np.zeros_like(mean)
            sig = snippets[:, int(1 / bin_size):int(2 / bin_size)].mean(axis=1)
            base = snippets[:, :int(1 / bin_size)].mean(axis=1)
            if v in [1, -1]:
                app_av_ch[v] = sig

            t_val, p_val = scipy.stats.ttest_rel(base, sig)
            if smooth_win and smooth_win > 0:
                win_bins = max(1, int(round(smooth_win / bin_size)))
                if win_bins > 1:
                    mean = uniform_filter1d(mean, size=win_bins, mode='nearest')
                    sem = uniform_filter1d(sem, size=win_bins, mode='nearest')

            psth_mean[v][ch, :] = mean
            psth_sem[v][ch, :] = sem
            p_vals[v][ch] = p_val
            t_vals[v][ch] = t_val

        av_arr = np.asarray(app_av_ch.get(-1, []))
        app_arr = np.asarray(app_av_ch.get(1, []))
        if av_arr.size > 0 and app_arr.size > 0:
            t_app_av_temp, p_app_av_temp = scipy.stats.ttest_ind(av_arr, app_arr)
        else:
            t_app_av_temp, p_app_av_temp = np.nan, np.nan
        t_app_av.append(t_app_av_temp)
        p_app_av.append(p_app_av_temp)

    t_stats = pd.DataFrame({
        't_app': t_vals.get(1, np.full(n_ch, np.nan)),
        'p_app': p_vals.get(1, np.full(n_ch, np.nan)),
        't_av': t_vals.get(-1, np.full(n_ch, np.nan)),
        'p_av': p_vals.get(-1, np.full(n_ch, np.nan)),
        't_app_av': t_app_av,
        'p_app_av': p_app_av
    })
    return t_centers, psth_mean, psth_sem, t_stats
