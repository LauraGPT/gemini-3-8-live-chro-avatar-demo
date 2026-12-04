import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("JEV_MODEL_DIR", ROOT / "models" / "jev-tiny-int8"))
THREADS = int(os.environ.get("JEV_THREADS", "0"))

SAMPLE_RATE = 16000
MAX_BLOCK = 16
STATE_NAMES = ("conv_states", "recurrent_states", "past_keys", "past_values")
