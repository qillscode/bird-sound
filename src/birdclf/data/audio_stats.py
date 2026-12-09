"""Read audio file properties without decoding the whole file."""
from pathlib import Path

import soundfile as sf


def audio_info(path: Path) -> dict:
    """Sample rate, channels, duration. Falls back to librosa if libsndfile can't read it."""
    try:
        info = sf.info(str(path))
        return {"sr": info.samplerate, "channels": info.channels, "duration": info.duration}
    except Exception:
        import librosa
        return {
            "sr": librosa.get_samplerate(str(path)),
            "channels": None,
            "duration": librosa.get_duration(path=str(path)),
        }


def n_windows(length_sec: float, window_sec: float, hop_sec: float) -> int:
    """Number of sliding windows a recording yields (at least 1)."""
    if length_sec <= window_sec:
        return 1
    return int((length_sec - window_sec) // hop_sec) + 1
