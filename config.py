"""
Configuration module for BCI channel quality assessment (online pipeline).
"""

from pathlib import Path

# ============================================================================
# FILE PATHS
# ============================================================================

RECORDING_BASE_PATH = r'Z:\Levy\BCI_Experiment\Recordings'


CHANNEL_SELECTOR_DIR = Path(__file__).parent

# ============================================================================
# RECORDING PARAMETERS
# ============================================================================

FS = 30000
FS_HI_RES = 2000

EVENT_LOG_TYPE = 'old'
ONLINE_SPIKES_TYPE = 'new'
# ============================================================================
# FIRING RATE SEGMENT ANALYSIS
# ============================================================================

FR_SEGMENT_DURATION_SEC = 60

# Bin width (seconds) for the recording-stability heatmap shown before the
# per-session pipeline. Smaller = finer time resolution but larger matrix.
STABILITY_BIN_SEC = 1.0

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================

N_SPIKES_OVERLAY = 200
# MAX_PER_PAGE = 5
# FIGURE_WIDTH = 12
# FIGURE_HEIGHT = 8

