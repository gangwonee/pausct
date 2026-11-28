import numpy as np

def load_apertures_npz(filepath):
    with np.load(filepath, allow_pickle=False) as loaded:
        apertures = {key: loaded[key] for key in loaded.files}
    if "positions" not in apertures:
        raise KeyError("Aperture archive must contain 'positions'.")
    if "point_offsets" in apertures:
        offsets = apertures.pop("point_offsets")
        if (offsets.ndim != 1 or len(offsets) < 2 or offsets[0] != 0
                or offsets[-1] != len(apertures["positions"]) or np.any(np.diff(offsets) <= 0)):
            raise ValueError("point_offsets must delimit the per-element quadrature arrays.")
        for key in ("positions", "apodization", "quadrature_weights"):
            apertures[key] = list(np.split(apertures[key], offsets[1:-1]))
    return apertures

def load_p0_npz(filepath):
    with np.load(filepath, allow_pickle=False) as obj:
        return np.asarray(obj["p0"], dtype=np.float32)


def load_transmit_waveform_npz(filepath, dt, key="pressure"):
    # Waveforms: (L,), (1, L), or (Ns, L); shared output: (L,).
    if key not in ["pressure", "velocity"]:
        raise ValueError(f"key {key} must be either 'pressure' or 'velocity'")

    with np.load(filepath, allow_pickle=False) as loaded:
        waveform = np.asarray(loaded[key], dtype=np.float32)
        dt_source = loaded["dt"].item()
    if waveform.ndim == 2 and waveform.shape[0] == 1:
        waveform = waveform[0]
    if not np.isclose(dt_source, dt, rtol=1e-3, atol=0):
        raise ValueError(f"Source dt ({dt_source}) must match dt ({dt}).")
    if waveform.ndim not in (1, 2):
        raise ValueError(
            f"Waveform must have 1 or 2 dimensions, got {waveform.shape}."
        )
    return waveform

def load_receive_response_npz(filepath):
    # Response: (L,), (L, 1), or (L, Nr), with time on axis 0.
    with np.load(filepath, allow_pickle=False) as loaded:
        response = np.asarray(loaded["response"], dtype=np.float32)
    if response.ndim == 2 and response.shape[1] == 1:
        response = response[:, 0]
    if response.ndim not in (1, 2):
        raise ValueError(
            f"Receive ETIR must have 1 or 2 dimensions, got {response.shape}."
        )
    return response
