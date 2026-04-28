"""
Recording-stability evaluation and interactive analysis-window selection.

Workflow:
  1. compute_stability(date_dir, block) -> per-channel firing rate matrix
     (channels x time bins) at config.STABILITY_BIN_SEC resolution.
  2. pick_window_interactive(stability) -> click-based GUI to choose t_start /
     t_end on the heatmap. Buttons: Reset / Skip / Proceed.
  3. run_pipeline_per_session.run_online_pipeline(date_dir, block,
        t_start_sec, t_end_sec) runs the full pipeline with the chosen window.

Use run_with_stability_gui(date_dir, block) to chain all three.
To skip the GUI, call run_online_pipeline(...) directly with the desired
t_start_sec / t_end_sec in seconds-from-recording-start.
"""

import numpy as np
from pathlib import Path

import config
import data_loader


def compute_stability(date_dir=None, block=None):
    """
    Bin per-channel firing rate from spikes.mat at STABILITY_BIN_SEC resolution.

    Returns
    -------
    dict with keys:
        date_dir, block, fr_matrix (n_ch, n_bins),
        time_sec (1-D bin centers, t=0 at recording start),
        bin_sec, electrode_ids, recording_duration_sec,
        first_event_sec, last_event_sec
    """
    base_path = Path(config.RECORDING_BASE_PATH)
    if date_dir is None:
        date_dir, auto_block = data_loader.find_latest_session(base_path)
        if block is None:
            block = auto_block
    elif block is None:
        block = data_loader.find_latest_block(base_path / date_dir)

    block = int(block)
    block_path = base_path / date_dir / f'cond_block_{block}'

    event_log = block_path / f'event_log_cond_{block}.csv'
    time_start_path = block_path / 'timeStart.bin'
    spikes_path = block_path / 'spikes.mat'
    waveforms_path = block_path / 'waveforms.mat'

    for p in (event_log, time_start_path, spikes_path, waveforms_path):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    cs_time = data_loader.load_event_log(event_log, type=config.EVENT_LOG_TYPE)
    time_start = data_loader.load_time_start(time_start_path)

    online_spikes, online_elec, online_wf = data_loader.load_online_spikes(
        spikes_path, waveforms_path
    )
    online_spikes_df = data_loader.make_online_spikes_df(
        online_spikes, online_elec, online_wf.T, start_ts=None, end_ts=None
    )

    bin_sec = float(config.STABILITY_BIN_SEC)
    fs = float(config.FS)

    spike_max_samp = max(
        (ts.max() for ts in online_spikes_df['timestamps_samp'] if len(ts) > 0),
        default=cs_time['timestamps'].iloc[-1],
    )
    end_sec = max(
        (spike_max_samp - time_start) / fs,
        (cs_time['timestamps'].iloc[-1] - time_start) / fs + 2.0,
    )
    n_bins = max(1, int(np.ceil(end_sec / bin_sec)))

    edges_samp = time_start + np.arange(n_bins + 1) * bin_sec * fs
    centers_sec = (edges_samp[:-1] - time_start) / fs + bin_sec / 2.0

    n_ch = len(online_spikes_df)
    fr_matrix = np.zeros((n_ch, n_bins), dtype=float)
    for i, ts in enumerate(online_spikes_df['timestamps_samp']):
        if len(ts) == 0:
            continue
        counts, _ = np.histogram(np.asarray(ts), bins=edges_samp)
        fr_matrix[i] = counts / bin_sec

    first_event_sec = (cs_time['timestamps'].iloc[0] - time_start) / fs
    last_event_sec = (cs_time['timestamps'].iloc[-1] - time_start) / fs

    print(f"Stability: {n_ch} channels x {n_bins} bins of {bin_sec}s "
          f"({end_sec:.1f}s total). Events span "
          f"{first_event_sec:.1f}-{last_event_sec:.1f}s.")

    return {
        'date_dir': date_dir,
        'block': block,
        'fr_matrix': fr_matrix,
        'time_sec': centers_sec,
        'bin_sec': bin_sec,
        'electrode_ids': online_spikes_df['electrodeID'].to_numpy(),
        'recording_duration_sec': end_sec,
        'first_event_sec': first_event_sec,
        'last_event_sec': last_event_sec,
    }


def pick_window_interactive(stability, vmax_pct=99):
    """
    Show the stability heatmap and let the user click to pick t_start / t_end.

    Click 1 sets t_start (red), click 2 sets t_end (red). Further clicks
    cycle: 3rd click resets and sets a new t_start, etc.
    Buttons: Reset clears, Skip returns (None, None), Proceed returns the
    selected (t_start_sec, t_end_sec).

    Returns
    -------
    (t_start_sec, t_end_sec) or (None, None) if Skip was pressed.
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    orig_backend = matplotlib.get_backend()
    needs_switch = ('inline' in orig_backend.lower()
                    or orig_backend.lower().endswith('agg')
                    and 'tk' not in orig_backend.lower()
                    and 'qt' not in orig_backend.lower())
    if needs_switch:
        for backend in ('TkAgg', 'QtAgg', 'Qt5Agg'):
            try:
                plt.switch_backend(backend)
                break
            except (ImportError, ValueError):
                continue

    fr = stability['fr_matrix']
    t = stability['time_sec']
    bin_sec = stability['bin_sec']

    fig, ax = plt.subplots(figsize=(11, 6))
    plt.subplots_adjust(bottom=0.22, top=0.88)

    vmax = float(np.nanpercentile(fr, vmax_pct)) if fr.size else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    rec_end_sec = float(stability['recording_duration_sec'])
    start_color = '#39ff14'   # bright green
    end_color = '#ff2d2d'     # bright red

    extent = [t[0] - bin_sec / 2, t[-1] + bin_sec / 2, fr.shape[0], 0]
    im = ax.imshow(fr, aspect='auto', interpolation='nearest', cmap='viridis',
                   vmin=0, vmax=vmax, extent=extent)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Firing rate (Hz)')
    ax.set_xlabel('Time from recording start (s)')
    ax.set_ylabel('Channel index')
    ax.set_title(
        f"{stability['date_dir']}  block {stability['block']}  "
        f"— click 1: t_start (green), click 2: t_end (red)\n"
        f"events span {stability['first_event_sec']:.1f}"
        f"-{stability['last_event_sec']:.1f}s (white dotted)"
    )
    ax.axvline(stability['first_event_sec'], color='white', lw=0.8, ls=':', alpha=0.7)
    ax.axvline(stability['last_event_sec'], color='white', lw=0.8, ls=':', alpha=0.7)

    state = {
        't_start': None, 't_end': None, 'click_idx': 0,
        'vline_start': None, 'vline_end': None,
        'result': (None, None),
    }

    status = ax.text(
        0.01, 1.005, 'start: -    end: -', transform=ax.transAxes,
        ha='left', va='bottom', fontsize=10
    )

    def update_status():
        s = f"{state['t_start']:.2f}s" if state['t_start'] is not None else "-"
        e = f"{state['t_end']:.2f}s" if state['t_end'] is not None else "-"
        status.set_text(f"start: {s}    end: {e}")
        fig.canvas.draw_idle()

    def clear_start_line():
        if state['vline_start'] is not None:
            state['vline_start'].remove()
            state['vline_start'] = None

    def clear_end_line():
        if state['vline_end'] is not None:
            state['vline_end'].remove()
            state['vline_end'] = None

    def reset_lines():
        clear_start_line()
        clear_end_line()
        state['t_start'] = None
        state['t_end'] = None
        state['click_idx'] = 0

    def set_start(x):
        clear_start_line()
        state['t_start'] = x
        state['vline_start'] = ax.axvline(x, color=start_color, lw=1.8)

    def set_end(x):
        clear_end_line()
        state['t_end'] = x
        state['vline_end'] = ax.axvline(x, color=end_color, lw=1.8)

    def on_click(event):
        if event.inaxes is not ax or event.xdata is None:
            return
        x = float(event.xdata)
        if state['click_idx'] % 2 == 0:
            # Fresh start: clear both, set new start
            clear_end_line()
            state['t_end'] = None
            set_start(x)
            state['click_idx'] = 1
        else:
            if state['t_start'] is not None and x <= state['t_start']:
                print(f"Ignored: t_end ({x:.2f}s) must be after "
                      f"t_start ({state['t_start']:.2f}s).")
                return
            set_end(x)
            state['click_idx'] = 2
        update_status()

    fig.canvas.mpl_connect('button_press_event', on_click)

    # Buttons row: Reset | Skip | Start=rec | End=rec | Proceed
    ax_reset = plt.axes([0.08, 0.05, 0.11, 0.06])
    ax_skip = plt.axes([0.21, 0.05, 0.11, 0.06])
    ax_start_rec = plt.axes([0.34, 0.05, 0.15, 0.06])
    ax_end_rec = plt.axes([0.51, 0.05, 0.15, 0.06])
    ax_proceed = plt.axes([0.68, 0.05, 0.13, 0.06])
    btn_reset = Button(ax_reset, 'Reset')
    btn_skip = Button(ax_skip, 'Skip')
    btn_start_rec = Button(ax_start_rec, 'Start = rec start')
    btn_end_rec = Button(ax_end_rec, 'End = rec end')
    btn_proceed = Button(ax_proceed, 'Proceed')

    def on_proceed(event):
        if state['t_start'] is None or state['t_end'] is None:
            print("Pick both t_start and t_end before proceeding "
                  "(or use the 'Start = rec start' / 'End = rec end' buttons).")
            return
        if state['t_end'] <= state['t_start']:
            print(f"Invalid window: t_end ({state['t_end']:.2f}s) must be "
                  f"after t_start ({state['t_start']:.2f}s).")
            return
        state['result'] = (state['t_start'], state['t_end'])
        plt.close(fig)

    def on_skip(event):
        # Skip = run the pipeline over the whole recording (no manual window).
        state['result'] = (0.0, rec_end_sec)
        plt.close(fig)

    def on_reset(event):
        reset_lines()
        update_status()

    def on_start_rec(event):
        set_start(0.0)
        # If an end was already chosen and is still > 0, keep it; otherwise
        # leave click_idx so the next click sets the end.
        if state['t_end'] is not None and state['t_end'] > 0.0:
            state['click_idx'] = 2
        else:
            state['click_idx'] = 1
        update_status()

    def on_end_rec(event):
        if state['t_start'] is not None and rec_end_sec <= state['t_start']:
            print(f"Recording end ({rec_end_sec:.2f}s) is not after "
                  f"t_start ({state['t_start']:.2f}s); ignored.")
            return
        set_end(rec_end_sec)
        state['click_idx'] = 2
        update_status()

    btn_proceed.on_clicked(on_proceed)
    btn_skip.on_clicked(on_skip)
    btn_reset.on_clicked(on_reset)
    btn_start_rec.on_clicked(on_start_rec)
    btn_end_rec.on_clicked(on_end_rec)

    # Keep button widgets alive across plt.show
    fig._stability_widgets = (
        btn_proceed, btn_skip, btn_reset, btn_start_rec, btn_end_rec,
    )

    plt.show(block=True)

    if needs_switch:
        try:
            plt.switch_backend(orig_backend)
        except (ImportError, ValueError):
            pass

    return state['result']


def run_with_stability_gui(date_dir=None, block=None):
    """
    Compute stability heatmap, open the GUI for window selection, then run
    the full per-session pipeline with the chosen bounds.

    GUI buttons:
      Proceed  -> run with the clicked t_start / t_end
      Skip     -> run with the whole recording (t_start=0, t_end=rec end)
    Closing the window without pressing a button aborts: returns None and
    does not run the pipeline.

    To bypass the GUI entirely, call
        run_pipeline_per_session.run_online_pipeline(
            date_dir, block, t_start_sec=..., t_end_sec=...)
    directly.
    """
    import run_pipeline_per_session

    stab = compute_stability(date_dir, block)
    t_start_sec, t_end_sec = pick_window_interactive(stab)
    if t_start_sec is None or t_end_sec is None:
        print("Window selection aborted (no button pressed). Pipeline not run.")
        return None

    print(f"Selected window: {t_start_sec:.2f}s - {t_end_sec:.2f}s")
    return run_pipeline_per_session.run_online_pipeline(
        date_dir=stab['date_dir'], block=stab['block'],
        t_start_sec=t_start_sec, t_end_sec=t_end_sec,
    )
