"""
Run the online channel quality pipeline for a single session.

Auto-detects the latest recording date and highest conditioning block
if DATE and BLOCK are left as None.
"""
import run_pipeline_per_session

# === USER CONFIGURATION ===================================================
DATE = None   # None = latest folder in Z:\Levy\BCI_Experiment\Recordings
              # Or set explicitly, e.g. "20260101_1"
BLOCK = None  # None = highest cond_block_X in that date folder
              # Or set explicitly, e.g. 1
# ===========================================================================

if __name__ == "__main__":
    run_pipeline_per_session.run_online_pipeline(DATE, BLOCK)
