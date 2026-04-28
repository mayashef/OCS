"""
Pipeline entry point for BCI channel quality assessment (online pipeline).
"""

import numpy as np
import pandas as pd
import warnings
from pathlib import Path

import config
import data_loader
import quality_metrics
import compute_psths

warnings.filterwarnings('ignore')


def run_online_pipeline(date_dir=None, block=None, t_start_sec=None, t_end_sec=None):
    """
    Run the online channel quality pipeline for a single session.

    Parameters
    ----------
    date_dir : str or None
        Recording directory name (e.g. "20260101_1").
        If None, auto-detects the latest available session.
    block : int or None
        Block number.
        If None, auto-detects the highest cond_block_X in the date directory.
    t_start_sec, t_end_sec : float or None
        Manual analysis window in seconds from recording start (t=time_start).
        If either is None, the corresponding bound is auto-derived from the
        event log (first event - 1s, last event + 2s).

    Returns
    -------
    df_matrics : pd.DataFrame
        Processed channel metrics (also saved to CSV and pickle).
    """
    base_path = Path(config.RECORDING_BASE_PATH)

    # --- Auto-detect date and block if not specified ---
    if date_dir is None:
        date_dir, auto_block = data_loader.find_latest_session(base_path)
        if block is None:
            block = auto_block
    elif block is None:
        block = data_loader.find_latest_block(base_path / date_dir)

    block = int(block)
    session_path = base_path / date_dir
    block_path = session_path / f'cond_block_{block}'

    print("=" * 60)
    print(f"ONLINE PIPELINE: {date_dir}, block {block}")
    print("=" * 60)

    # --- Validate paths ---
    if not session_path.exists():
        raise FileNotFoundError(
            f"Session directory not found: {session_path}\n"
            f"Available directories: {[d.name for d in base_path.iterdir() if d.is_dir()][:10]}"
        )

    if not block_path.exists():
        available_blocks = [
            d.name for d in session_path.iterdir()
            if d.is_dir() and d.name.startswith('cond_block_')
        ]
        raise FileNotFoundError(
            f"Block directory not found: {block_path}\n"
            f"Available blocks: {available_blocks}"
        )

    # Check required files
    required_files = {
        'timeStart.bin': block_path / 'timeStart.bin',
        'event_log': block_path / f'event_log_cond_{block}.csv',
        'spikes.mat': block_path / 'spikes.mat',
        'waveforms.mat': block_path / 'waveforms.mat',
    }
    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path} ({name})")

    hires_files = list(block_path.glob('hires_*.bin'))
    if len(hires_files) == 0:
        raise FileNotFoundError(f"No hires_*.bin files found in {block_path}")

    # --- Step 1: Load event log and timing ---
    print("\n[1/6] Loading event log and timing...")
    cs_time = data_loader.load_event_log(
        required_files['event_log'], type=config.EVENT_LOG_TYPE
    )
    time_start = data_loader.load_time_start(required_files['timeStart.bin'])

    if t_start_sec is not None:
        start_ts = time_start + t_start_sec * config.FS
        print(f"  Using manual t_start = {t_start_sec:.2f}s "
              f"(sample {int(start_ts)})")
    else:
        start_ts = cs_time['timestamps'].iloc[0] - config.FS * 1

    if t_end_sec is not None:
        end_ts = time_start + t_end_sec * config.FS
        print(f"  Using manual t_end   = {t_end_sec:.2f}s "
              f"(sample {int(end_ts)})")
    else:
        end_ts = cs_time['timestamps'].iloc[-1] + config.FS * 2

    if start_ts >= end_ts:
        raise ValueError(
            f"Invalid time window: start_ts={start_ts} >= end_ts={end_ts}. "
            f"Check event log timestamps."
        )

    # Restrict events to the analysis window so spike-PSTH, t-stats, and trial
    # counts only see in-window trials. Default bounds (first event - 1s, last
    # event + 2s) keep all events, so this is a no-op in default mode.
    in_window = (cs_time['timestamps'] >= start_ts) & \
                (cs_time['timestamps'] <= end_ts)
    n_excluded = int((~in_window).sum())
    if n_excluded > 0:
        print(f"  Excluding {n_excluded}/{len(cs_time)} events outside the "
              f"analysis window")
    cs_time = cs_time[in_window].reset_index(drop=True)
    if len(cs_time) == 0:
        raise ValueError(
            f"No events fall within the analysis window "
            f"({(start_ts - time_start) / config.FS:.2f}s - "
            f"{(end_ts - time_start) / config.FS:.2f}s). "
            f"Widen t_start_sec / t_end_sec."
        )

    start_ts_hi_res = (start_ts - time_start) / config.FS * config.FS_HI_RES
    end_ts_hi_res = (end_ts - time_start) / config.FS * config.FS_HI_RES

    if start_ts_hi_res < 0:
        print(f"  WARNING: start_ts_hi_res={start_ts_hi_res:.0f} is negative. "
              f"Event before recording start? Clamping to 0.")
        start_ts_hi_res = 0

    n_trials = len(cs_time)
    duration_min = (end_ts - start_ts) / (config.FS * 60)

    if duration_min > 60:
        print(f"  WARNING: Session duration is {duration_min:.1f} min (unusually long)")
    elif duration_min < 1:
        print(f"  WARNING: Session duration is {duration_min:.1f} min (unusually short)")

    print(f"  Date: {date_dir}, Block: {block}")
    print(f"  Duration: {duration_min:.1f} minutes")
    print(f"  Trials: {n_trials}")

    # --- Step 2: Load hi-res continuous data ---
    print("\n[2/6] Loading hi-res continuous data...")
    data, elec_nums = data_loader.load_continuous_binary(
        block_path,
        start_sample=int(start_ts_hi_res),
        end_sample=int(end_ts_hi_res)
    )

    # --- Step 3: Load online spikes ---
    print("\n[3/6] Loading online spikes...")
    online_spikes, online_elec, online_wf = data_loader.load_online_spikes(
        required_files['spikes.mat'],
        required_files['waveforms.mat']
    )

    online_spikes_df = data_loader.make_online_spikes_df(
        online_spikes, online_elec, online_wf.T,
        start_ts=start_ts, end_ts=end_ts,
    )

    total_spikes = sum(len(ts) for ts in online_spikes_df['timestamps_samp'])
    print(f"  Loaded {len(online_spikes_df)} electrodes, {total_spikes:,} total spikes")

    # Filter hi-res data to electrodes with spikes
    spike_elec_mask = np.isin(elec_nums, online_elec)
    n_matched = spike_elec_mask.sum()
    n_total_hires = len(elec_nums)

    if n_matched == 0:
        raise ValueError(
            f"No electrode overlap between hi-res data ({n_total_hires} electrodes) "
            f"and spike data ({len(online_elec)} electrodes). "
            f"Check electrode IDs."
        )

    print(f"  Electrode overlap: {n_matched}/{n_total_hires} hi-res channels "
          f"matched to {len(online_elec)} spike channels")

    data = data[spike_elec_mask, :]
    elec_nums = elec_nums[spike_elec_mask]

    # --- Step 4: Compute PSTH and SBP ---
    print("\n[4/6] Computing PSTH (spikes)...")
    _, psth_mean, psth_sem, t_stats_spikes = compute_psths.compute_valence_psths(
        spikes_df=online_spikes_df,
        events_df=cs_time,
        spike_col='timestamps_samp',
        cs_col='timestamps',
        valence_col='valence',
        t_pre=1.0 * config.FS,
        t_post=2.0 * config.FS,
        bin_size=0.05 * config.FS,
        smooth_win=0.15 * config.FS
    )

    print("\n[4/6] Computing SBP...")
    events_df_for_sbp = cs_time.copy()
    events_df_for_sbp['timestamps'] = events_df_for_sbp['timestamps'] - start_ts
    _, sbp_mean, sbp_sem, t_stats_sbp = compute_psths.compute_valence_psths_sbp(
        sbp=abs(data),
        events_df=events_df_for_sbp,
        fs=2000.0,
        cs_col='timestamps',
        valence_col='valence',
        t_pre=1.0,
        t_post=2.0,
        bin_size=0.05,
        smooth_win=0.15,
        cs_in_samples=False
    )

    # Align SBP arrays to online_spikes_df electrode order. The hi-res `data` was
    # filtered to electrodes that overlap with online spikes, so sbp_mean/sbp_sem
    # have n_matched rows. channel_metrics has one row per online electrode, so
    # online electrodes missing from hi-res need NaN-filled SBP rows.
    target_elecs = online_spikes_df['electrodeID'].to_numpy().astype(int)
    elec_to_idx = {int(e): i for i, e in enumerate(elec_nums)}
    n_missing = sum(1 for e in target_elecs if int(e) not in elec_to_idx)
    if n_missing > 0:
        print(f"  {n_missing}/{len(target_elecs)} online electrodes missing from "
              f"hi-res data; SBP rows will be NaN for those channels")
    for d in (sbp_mean, sbp_sem):
        for v, arr in list(d.items()):
            aligned = np.full((len(target_elecs), arr.shape[1]), np.nan, dtype=arr.dtype)
            for i, e in enumerate(target_elecs):
                src = elec_to_idx.get(int(e))
                if src is not None:
                    aligned[i] = arr[src]
            d[v] = aligned

    # Align t_stats_sbp the same way: it has one row per filtered hi-res
    # electrode, but downstream per-row indexing assumes one row per
    # online_spikes_df channel.
    t_stats_sbp = t_stats_sbp.copy()
    t_stats_sbp.index = np.asarray(elec_nums).astype(int)
    t_stats_sbp = t_stats_sbp.reindex(target_elecs).reset_index(drop=True)

    # Verify PSTH shapes
    for v in psth_mean:
        if psth_mean[v].shape[0] != len(online_spikes_df):
            raise ValueError(
                f"PSTH shape mismatch: psth_mean[{v}] has {psth_mean[v].shape[0]} rows "
                f"but online_spikes_df has {len(online_spikes_df)} rows"
            )

    # --- Step 5: Extract quality metrics ---
    print("\n[5/6] Extracting waveform features and computing quality metrics...")

    n_empty = sum(
        1 for wf in online_spikes_df['waveforms']
        if wf.shape[0] == 0 or wf.size == 0
    )
    if n_empty > 0:
        print(f"  {n_empty}/{len(online_spikes_df)} electrodes have no spikes; "
              f"waveform features will be NaN for those channels")

    waveform_features = []
    for idx, row in online_spikes_df.iterrows():
        features = quality_metrics.extract_waveform_features(row['waveforms'])
        features['electrode_id'] = int(row['electrodeID'])
        sbp_pvals = t_stats_sbp.iloc[idx][['p_app', 'p_av', 'p_app_av']].to_numpy(
            dtype=float
        )
        spike_pvals = t_stats_spikes.iloc[idx][['p_app', 'p_av', 'p_app_av']].to_numpy(
            dtype=float
        )
        p_sbp = bool(np.any(sbp_pvals < .05))  # NaN < 0.05 is False
        p_spikes = bool(np.any(spike_pvals < .05))
        features['label'] = (
            ''.join(chr(x) for x in row['label'])
            if isinstance(row['label'], np.ndarray)
            else str(row['label'])
        )
        features['p_sbp'] = p_sbp
        features['p_spikes'] = p_spikes
        waveform_features.append(features)

    quality_metrics_list = []
    for idx, features in enumerate(waveform_features):
        row = online_spikes_df.iloc[idx]
        snr = quality_metrics.calculate_snr(row['waveforms'], features['mean_waveform'])
        firing_stats = quality_metrics.calculate_firing_stats(
            row['timestamps_samp'], fs=config.FS,
            t_start=start_ts, t_end=end_ts,
        )
        metrics = {
            'electrode_id': features['electrode_id'],
            'label': features['label'],
            'amplitude': features['amplitude'],
            'peak_trough_ratio': features['peak_trough_ratio'],
            'spike_width': features['spike_width'],
            'snr': snr,
            'firing_rate': firing_stats['firing_rate'],
            'firing_rate_min': firing_stats['firing_rate_min'],
            'firing_rate_max': firing_stats['firing_rate_max'],
            'firing_rate_std': firing_stats['firing_rate_std'],
            'n_spikes': firing_stats['n_spikes'],
            'isis': firing_stats['isis'] / config.FS,
            'mean_waveform': features['mean_waveform'],
            'waveform': features['waveforms'],
            'ptp': features['ptp'],
            'peak_voltage': features['peak_voltage'],
            'trough_voltage': features['trough_voltage'],
            'p_spikes': features['p_spikes'],
            'p_sbp': features['p_sbp'],
            'is_fiber': (features['peak_idx'] < features['trough_idx']),
            'fr_batches': firing_stats['firing_rate_batches'],
        }
        quality_metrics_list.append(metrics)

    print(f"  Calculated metrics for {len(quality_metrics_list)} electrodes")

    channel_metrics = pd.DataFrame(quality_metrics_list)

    # Check for NaN in critical columns
    for col in ['amplitude', 'snr', 'firing_rate']:
        if col in channel_metrics.columns:
            n_nan = channel_metrics[col].isna().sum()
            if n_nan > 0:
                print(f"  WARNING: {n_nan} NaN values in '{col}' column")

    sbp_metrics = quality_metrics.compute_continuous_metrics(data=data, fs=2000)
    sbp_metrics['electrode_id'] = elec_nums.tolist()
    channel_metrics = channel_metrics.merge(sbp_metrics, on='electrode_id', how='left')
    channel_metrics.rename(columns={
        'electrode_id': 'channel',
        'firing_rate': 'spike_rate_hz',
        'snr': 'wvf_snr',
        'waveform': 'waveforms'
    }, inplace=True)

    # --- Step 6: Save outputs ---
    print("\n[6/6] Saving results...")

    output_dir = config.CHANNEL_SELECTOR_DIR
    matrics_dir = output_dir / 'df_matrics_per_day'
    matrics_dir.mkdir(parents=True, exist_ok=True)

    save_csv_path = matrics_dir / f"{date_dir}_block_{block}_channel_metrics.csv"
    save_pkl_path = matrics_dir / f"df_matrics_{date_dir}_{block}.pkl"

    df_matrics = data_loader.save_channel_metrics_with_psth(
        df=channel_metrics,
        mean_psth=psth_mean,
        sem_psth=psth_sem,
        mean_sbp=sbp_mean,
        sem_sbp=sbp_sem,
        output_csv=str(save_csv_path),
    )

    df_matrics.to_pickle(str(save_pkl_path))
    print(f"Pickle saved -> {save_pkl_path}")

    # --- Final summary ---
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print(f"  Session:    {date_dir}, block {block}")
    print(f"  Duration:   {duration_min:.1f} min")
    print(f"  Trials:     {n_trials}")
    print(f"  Channels:   {len(df_matrics)}")
    print(f"  Total spikes: {total_spikes:,}")
    print(f"  CSV:        {save_csv_path}")
    print(f"  Pickle:     {save_pkl_path}")
    print("=" * 60)

    return df_matrics
