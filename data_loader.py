"""
Data loading functions for BCI spike analysis (online pipeline).

This module handles loading of:
- Online spike data (spikes_with_wf.mat)
- Hi-res continuous binary data (hires_*.bin)
- Event logs and timing files
- Channel metrics CSV generation
"""

import re
import json
import time
import h5py
import numpy as np
import pandas as pd
import scipy.io as sio
from pathlib import Path
import config

# ============================================================================
# SESSION DISCOVERY
# ============================================================================


def find_latest_session(base_path):
    """
    Scan RECORDING_BASE_PATH for the latest recording session.

    Looks for directories matching YYYYMMDD_N pattern, picks the most recent
    date, then finds the highest cond_block_X within it.

    Parameters
    ----------
    base_path : str or Path
        Root recordings directory (e.g. Z:\\Levy\\BCI_Experiment\\Recordings)

    Returns
    -------
    (date_dir, block) : (str, int)

    Raises
    ------
    FileNotFoundError
        If no valid recording directories or conditioning blocks are found.
    """
    base = Path(base_path)
    if not base.exists():
        raise FileNotFoundError(f"Recording base path does not exist: {base}")

    date_dirs = []
    for d in base.iterdir():
        if d.is_dir() and re.match(r'^\d{8}_\d+$', d.name):
            date_dirs.append(d.name)

    if not date_dirs:
        raise FileNotFoundError(
            f"No recording directories matching YYYYMMDD_N found in {base}"
        )

    date_dirs.sort(reverse=True)
    date_dir = date_dirs[0]

    block = find_latest_block(base / date_dir)
    print(f"Auto-detected latest session: {date_dir}, block {block}")
    return date_dir, block


def find_latest_block(session_path):
    """
    Find the highest cond_block_X folder in a session directory.

    Parameters
    ----------
    session_path : str or Path

    Returns
    -------
    int
        Block number

    Raises
    ------
    FileNotFoundError
        If no cond_block_X directories found.
    """
    session_path = Path(session_path)
    blocks = []
    for d in session_path.iterdir():
        m = re.match(r'^cond_block_(\d+)$', d.name)
        if m and d.is_dir():
            blocks.append(int(m.group(1)))

    if not blocks:
        raise FileNotFoundError(
            f"No cond_block_X directories found in {session_path}"
        )

    return max(blocks)


# ============================================================================
# EVENT LOG & TIMING
# ============================================================================


def load_event_log(path, type='old'):
    """
    Load conditioning event log CSV.

    Parameters
    ----------
    path : str or Path
        Path to event_log_cond_{block}.csv
    type : str
        Type of event log format ('old' or 'new').

    Returns
    -------
    pd.DataFrame
        Columns: timestamps, valence
        Filtered to EventCode==6 and Param in [-1, 1].

    Raises
    ------
    FileNotFoundError
        If the event log file does not exist.
    ValueError
        If no conditioning events (EventCode==6, Param in [-1,1]) are found.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Event log not found: {path}")

    header = None if type == 'old' else 0
    cs_time = pd.read_csv(path, header=header)
    if type == 'old':
        cs_time.columns = ['Timestamp', 'angle', 'Value', 'EventCode', 'Param']

    out = cs_time[
        (cs_time['EventCode'] == 6) & (cs_time['Param'].isin([-1, 1]))
    ][['Timestamp', 'Param']].reset_index(drop=True)
    out.columns = ['timestamps', 'valence']

    if len(out) == 0:
        raise ValueError(
            f"No conditioning events (EventCode=6, Param in [-1,1]) found in {path}"
        )

    if len(out) < 10:
        print(f"  WARNING: Only {len(out)} conditioning trials found (expected >= 10)")

    return out


def load_time_start(path):
    """
    Read timeStart.bin — the recording start sample (int32).

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    int
        Recording start sample.

    Raises
    ------
    FileNotFoundError
        If timeStart.bin does not exist.
    ValueError
        If the value is non-positive.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"timeStart.bin not found: {path}")

    time_start = np.fromfile(str(path), dtype=np.int32)[0]

    if time_start <= 0:
        print(f"  WARNING: timeStart = {time_start} (non-positive, may be incorrect)")

    return int(time_start)


# ============================================================================
# HI-RES CONTINUOUS BINARY DATA
# ============================================================================


def load_continuous_binary(folder, start_sample, end_sample):
    """
    Load hi-res binary data from hires_*.bin files.

    Parameters
    ----------
    folder : str or Path
        Directory containing hires_*.bin files
    start_sample : int
        First sample to load (in hi-res samples)
    end_sample : int
        Last sample (exclusive) to load

    Returns
    -------
    data : np.ndarray, shape (n_electrodes, n_samples), float32
    elec_nums : np.ndarray, shape (n_electrodes,), int
        Sorted electrode IDs.

    Raises
    ------
    FileNotFoundError
        If no hires_*.bin files found in folder.
    """
    folder = Path(folder)
    files = sorted(folder.glob('hires_*.bin'))

    if len(files) == 0:
        raise FileNotFoundError(f"No hires_*.bin files found in {folder}")

    n_electrodes = len(files)
    elec_nums = np.zeros(n_electrodes, dtype=int)
    for i, f in enumerate(files):
        match = re.search(r'hires_(\d+)\.bin', f.name)
        elec_nums[i] = int(match.group(1))

    sort_idx = np.argsort(elec_nums)
    elec_nums = elec_nums[sort_idx]
    files = [files[j] for j in sort_idx]

    n_samples = int(end_sample - start_sample)
    if n_samples <= 0:
        raise ValueError(
            f"Invalid sample range: start={start_sample}, end={end_sample}"
        )

    # Clamp end_sample to actual file length (recording may have stopped early)
    file_n_samples = files[0].stat().st_size // 4
    if int(start_sample) + n_samples > file_n_samples:
        available = file_n_samples - int(start_sample)
        print(f"  WARNING: requested {n_samples} samples but file has only "
              f"{available} available from offset {int(start_sample)}. "
              f"Clamping to {available} samples ({(n_samples - available) / 2000:.2f}s short).")
        n_samples = available
        if n_samples <= 0:
            raise ValueError(
                f"start_sample={start_sample} is past end of file ({file_n_samples} samples)"
            )

    tic = time.perf_counter()
    data = np.zeros((n_electrodes, n_samples), dtype=np.float32)
    for i, f in enumerate(files):
        data[i, :] = np.fromfile(
            str(f), dtype=np.float32,
            count=n_samples, offset=int(start_sample) * 4
        )

    elapsed = time.perf_counter() - tic
    print(f"  Loaded {n_electrodes} electrodes x {n_samples} samples "
          f"({n_samples / 2000:.1f}s recording) in {elapsed:.1f}s")

    return data, elec_nums


# ============================================================================
# ONLINE SPIKE DATA
# ============================================================================


def load_online_spikes(spikes_mat_path, wf_mat_path):
    """
    Load online spike data from two separate .mat files:
      - spikes_mat_path : contains spike_timestamps and spike_electrodes
      - wf_mat_path     : contains wf (waveforms)

    Returns
    -------
    online_spikes : np.ndarray, dtype=object, shape (N,)
        Each element is a 1-D int64 array of spike timestamps.
    online_elec : np.ndarray, dtype=int64, shape (N,)
        Electrode ID for each unit.
    online_wf : np.ndarray, dtype=object, shape (N,)
        Each element is a 2-D float64 array of shape (52, n_spikes).
    """
    spikes_path = Path(spikes_mat_path)
    wf_path     = Path(wf_mat_path)

    if not spikes_path.exists():
        raise FileNotFoundError(f"Spike file not found: {spikes_path}")
    if not wf_path.exists():
        raise FileNotFoundError(f"Waveform file not found: {wf_path}")

    def _matlab_transpose(x):
        arr = np.asarray(x)
        return arr.T if arr.ndim >= 2 else arr

    # ── Load spikes + electrodes ──────────────────────────────────────────────
    online_spikes = online_elec = None

    try:
        mat = sio.loadmat(str(spikes_path), squeeze_me=True, struct_as_record=False)
        if "spike_timestamps" in mat and "spike_electrodes" in mat:
            online_spikes = _matlab_transpose(mat["spike_timestamps"])
            online_elec   = _matlab_transpose(mat["spike_electrodes"])
    except Exception:
        pass

    if online_spikes is None:
        with h5py.File(str(spikes_path), "r") as f:
            missing = [k for k in ("spike_timestamps", "spike_electrodes") if k not in f]
            if missing:
                raise KeyError(
                    f"Missing datasets {missing} in {spikes_path}. Found: {list(f.keys())}"
                )
            ts_raw = f["spike_timestamps"][()]
            online_spikes = np.empty(ts_raw.size, dtype=object)
            for i, ref in enumerate(ts_raw.flat):
                online_spikes[i] = np.array(f[ref][()]).squeeze()
            online_elec = f["spike_electrodes"][()].flatten()

    # ── Load waveforms ────────────────────────────────────────────────────────
    online_wf = None

    try:
        mat = sio.loadmat(str(wf_path), squeeze_me=True, struct_as_record=False)
        if "waveforms" in mat:
            online_wf = _matlab_transpose(mat["waveforms"])
    except Exception:
        pass

    if online_wf is None:
        with h5py.File(str(wf_path), "r") as f:
            if "waveforms" not in f:
                raise KeyError(f"Missing 'waveforms' dataset in {wf_path}. Found: {list(f.keys())}")
            wf_raw = f["waveforms"][()]
            online_wf = np.empty(wf_raw.size, dtype=object)
            for i, ref in enumerate(wf_raw.flat):
                online_wf[i] = np.array(f[ref][()]).T  # (n_spikes, 52) → (52, n_spikes)

    return online_spikes, online_elec, online_wf


def _to_object_vector(x):
    arr = np.asarray(x, dtype=object).squeeze()
    if arr.ndim == 0:
        return np.array([arr], dtype=object)
    if arr.ndim > 1:
        return arr.reshape(-1)
    return arr


def _as_1d_numeric(x):
    arr = np.asarray(x)
    while arr.dtype == object and arr.ndim > 0 and arr.size == 1:
        arr = np.asarray(arr.flat[0])
    return arr.reshape(-1)


def _as_2d_waveforms(wf, n_ts):
    wf = np.asarray(wf)
    while wf.dtype == object and wf.size == 1:
        wf = np.asarray(wf.flat[0])

    if wf.ndim == 1:
        wf = wf.reshape(1, -1)

    if wf.ndim == 2:
        if wf.shape[0] == n_ts:
            return wf
        if wf.shape[1] == n_ts:
            return wf.T
        if wf.shape[0] < wf.shape[1]:
            return wf.T

    return wf


def make_online_spikes_df(
    online_spikes, online_elec, online_wf,
    online_labels=None, start_ts=None, end_ts=None
):
    """
    Build a DataFrame from online spike arrays.

    Parameters
    ----------
    online_spikes : array-like, each element is 1-D timestamps
    online_elec : array-like, electrode IDs
    online_wf : array-like, each element is 2-D waveforms
    online_labels : array-like or None
    start_ts, end_ts : float or None
        Time window filter (in samples).

    Returns
    -------
    pd.DataFrame
        Columns: electrodeID, label, timestamps_samp, waveforms
    """
    elec = np.asarray(online_elec).squeeze()
    if elec.ndim > 1:
        elec = elec.reshape(-1)

    spikes = _to_object_vector(online_spikes)
    wfs = _to_object_vector(online_wf)
    labels = online_labels

    agg = {}
    for i, (e, ts_raw, wf_raw) in enumerate(zip(elec, spikes, wfs)):
        e = int(np.asarray(e).squeeze())
        label_i = e if labels is None else labels[i]

        ts = _as_1d_numeric(ts_raw)
        wf = _as_2d_waveforms(wf_raw, n_ts=len(ts))

        if wf.ndim == 2:
            m = min(len(ts), wf.shape[0])
            ts = ts[:m]
            wf = wf[:m, :]
        else:
            ts = np.array([], dtype=float)
            wf = np.empty((0, 0), dtype=float)

        if start_ts is not None:
            keep = ts >= start_ts
            ts = ts[keep]
            if wf.shape[0] == keep.shape[0]:
                wf = wf[keep, :]

        if end_ts is not None:
            keep = ts <= end_ts
            ts = ts[keep]
            if wf.shape[0] == keep.shape[0]:
                wf = wf[keep, :]

        if e not in agg:
            agg[e] = {"label": label_i, "ts": [], "wf": []}

        if ts.size > 0:
            agg[e]["ts"].append(ts)
            agg[e]["wf"].append(wf)

    rows = []
    for e in sorted(agg.keys()):
        ts_all = np.concatenate(agg[e]["ts"]) if agg[e]["ts"] else np.array([], dtype=float)
        wf_all = np.vstack(agg[e]["wf"]) if agg[e]["wf"] else np.empty((0, 0), dtype=float)
        rows.append({
            "electrodeID": e,
            "label": agg[e]["label"],
            "timestamps_samp": ts_all,
            "waveforms": wf_all
        })

    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise ValueError("No spike data found after building online spikes DataFrame")

    return df


# ============================================================================
# CSV EXPORT FUNCTIONS
# ============================================================================


def process_waveforms(waveforms, n_samples=52, n_overlay=config.N_SPIKES_OVERLAY):
    """Process waveforms into mean, std, and overlay traces."""
    if waveforms is None or len(waveforms) == 0:
        return [0] * n_samples, [0] * n_samples, []

    waveforms = np.array(waveforms)
    if waveforms.ndim == 1:
        waveforms = waveforms.reshape(1, -1)

    mean = np.mean(waveforms, axis=0).tolist()
    std = np.std(waveforms, axis=0).tolist()

    n_spikes = len(waveforms)
    if n_spikes <= n_overlay:
        sampled = waveforms
    else:
        idx = np.linspace(0, n_spikes - 1, n_overlay, dtype=int)
        sampled = waveforms[idx]

    overlay = sampled.tolist()
    return mean, std, overlay


def save_channel_metrics(df, output_csv='channel_metrics.csv', n_samples=52):
    """
    Process raw metrics DataFrame: encode waveforms, ISI, firing rate batches.
    Returns processed DataFrame (does NOT save — caller saves after PSTH is added).
    """
    out = df.copy()

    mean_wvfs, std_wvfs, overlays = [], [], []
    for wvfs in df['waveforms']:
        mean, std, overlay = process_waveforms(wvfs, n_samples=n_samples)
        mean_wvfs.append(json.dumps([round(v, 4) for v in mean]))
        std_wvfs.append(json.dumps([round(v, 4) for v in std]))
        flat_overlay = []
        for wvf in overlay:
            flat_overlay.extend([round(v, 2) for v in wvf])
        n_stored = len(overlay)
        overlays.append(f"{n_stored},{n_samples}|{','.join(map(str, flat_overlay))}")

    out['mean_waveform'] = mean_wvfs
    out['std_waveform'] = std_wvfs
    out['overlay_waveforms'] = overlays

    def encode_isi(v):
        if isinstance(v, np.ndarray):
            return json.dumps(v.tolist())
        if isinstance(v, list):
            return json.dumps(v)
        return json.dumps([])

    out['isis'] = df['isis'].map(encode_isi)
    out = out.drop(columns=['waveforms'], errors='ignore')

    for col in ['rms_uv', 'snr_db', 'spike_rate_hz', 'peak_amp_uv',
                'wvf_snr', 'wvf_consistency', 'noise_std',
                'ptp', 'peak_trough_ratio']:
        if col in out.columns:
            out[col] = out[col].round(4)

    fr_col = ('fr_per_batch' if 'fr_per_batch' in out.columns else
              'fr_batches' if 'fr_batches' in out.columns else None)
    if fr_col:
        def encode_fr(v):
            if isinstance(v, np.ndarray):
                return json.dumps(np.round(v, 4).tolist())
            if isinstance(v, list):
                return json.dumps([round(float(x), 4) for x in v])
            if isinstance(v, str):
                nums = re.findall(r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?', v)
                return json.dumps([round(float(x), 4) for x in nums])
            return json.dumps([])

        out['fr_per_batch'] = out[fr_col].map(encode_fr)
        if fr_col != 'fr_per_batch':
            out = out.drop(columns=[fr_col])

    return out


# ============================================================================
# PSTH / SBP COLUMN HELPERS
# ============================================================================


def _make_time_axis(t_start_ms, t_end_ms, n_bins):
    edges = np.linspace(t_start_ms, t_end_ms, n_bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    return centres


def _to_json(arr, decimals=4):
    return json.dumps([round(float(v), decimals) for v in arr])


def add_psth_columns(df, mean_psth, sem_psth, t_start_ms=-1000, t_end_ms=2000):
    """Add PSTH columns to processed DataFrame."""
    df = df.copy()
    valences = list(mean_psth.keys())
    n_ch = len(df)

    for v in valences:
        assert v in sem_psth, f"sem_psth missing key '{v}'"
        assert mean_psth[v].shape[0] == n_ch, \
            f"mean_psth['{v}'] has {mean_psth[v].shape[0]} rows, df has {n_ch}"
        assert sem_psth[v].shape[0] == n_ch, \
            f"sem_psth['{v}'] has {sem_psth[v].shape[0]} rows, df has {n_ch}"

    n_bins = mean_psth[valences[0]].shape[1]
    time_axis = _make_time_axis(t_start_ms, t_end_ms, n_bins)
    bin_width = (t_end_ms - t_start_ms) / n_bins

    print(f"PSTH: {n_bins} bins x {bin_width:.1f}ms  "
          f"({t_start_ms}-{t_end_ms}ms)  valences: {valences}")

    df['psth_time_axis'] = _to_json(time_axis, decimals=2)

    for v in valences:
        df[f'psth_{v}_mean'] = [_to_json(mean_psth[v][i]) for i in range(n_ch)]
        df[f'psth_{v}_sem'] = [_to_json(sem_psth[v][i]) for i in range(n_ch)]

    return df


def add_sbp_columns(df, mean_sbp, sem_sbp, t_start_ms=-1000, t_end_ms=2000):
    """Add SBP (Spike Band Power) columns to processed DataFrame."""
    if mean_sbp is None or sem_sbp is None:
        return df

    df = df.copy()
    valences = list(mean_sbp.keys())
    n_ch = len(df)

    for v in valences:
        assert v in sem_sbp, f"sem_sbp missing key '{v}'"
        assert mean_sbp[v].shape[0] == n_ch, f"mean_sbp['{v}'] rows mismatch"
        assert sem_sbp[v].shape[0] == n_ch, f"sem_sbp['{v}'] rows mismatch"

    n_bins = mean_sbp[valences[0]].shape[1]
    bin_width = (t_end_ms - t_start_ms) / n_bins
    print(f"SBP:  {n_bins} bins x {bin_width:.1f}ms  "
          f"({t_start_ms}-{t_end_ms}ms)  valences: {valences}")

    for v in valences:
        df[f'sbp_{v}_mean'] = [_to_json(mean_sbp[v][i]) for i in range(n_ch)]
        df[f'sbp_{v}_sem'] = [_to_json(sem_sbp[v][i]) for i in range(n_ch)]

    return df


def save_channel_metrics_with_psth(
    df, mean_psth, sem_psth,
    mean_sbp=None, sem_sbp=None,
    t_start_ms=-1000, t_end_ms=2000,
    output_csv='channel_metrics.csv',
    n_samples=52,
):
    """
    Full export pipeline:
      1. Process waveforms + ISI encoding (save_channel_metrics)
      2. Add PSTH columns
      3. Add SBP columns (if provided)
      4. Save to CSV
    """
    out = save_channel_metrics(df, output_csv=None, n_samples=n_samples)
    out = add_psth_columns(out, mean_psth, sem_psth, t_start_ms, t_end_ms)

    if mean_sbp is not None and sem_sbp is not None:
        out = add_sbp_columns(out, mean_sbp, sem_sbp, t_start_ms, t_end_ms)

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"Saved {len(out)} channels -> {output_csv}")
    print(f"Columns: {out.columns.tolist()}")

    # Verify output
    if not Path(output_csv).exists():
        raise RuntimeError(f"Failed to save CSV: {output_csv}")
    if Path(output_csv).stat().st_size == 0:
        raise RuntimeError(f"Saved CSV is empty: {output_csv}")

    return out
