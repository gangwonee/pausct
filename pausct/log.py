import logging
import sys
from pathlib import Path

import numpy as np


logger = logging.getLogger("pausct")


def setup_log(filename="run.log", overwrite=True, level=logging.INFO):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    mode = "w" if overwrite else "a"

    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(path, mode=mode, encoding="utf-8"),
        ],
        force=True,
    )


def log(*args, sep=" "):
    msg = sep.join(str(a) for a in args)
    logger.info(msg)


def _log_band(label, signal, dt, *, n_fft=None):
    from scipy.fft import rfft, rfftfreq

    signal = np.asarray(signal)
    if signal.size == 0:
        log(f"{label}: -6 dB band undefined (empty signal)")
        return
    if n_fft is None:
        n_fft = len(signal)
        signal = rfft(signal, axis=0)
    magnitude = np.abs(signal.reshape(len(signal), -1))
    peak = magnitude.max(axis=0)
    magnitude = magnitude[:, peak > 0]
    if magnitude.shape[1] == 0:
        log(f"{label}: -6 dB band undefined (zero signal)")
        return
    above = magnitude >= peak[peak > 0] * 10**(-6/20)
    frequency = rfftfreq(n_fft, float(dt)) * 1e-6
    low = frequency[above.argmax(axis=0)]
    high = frequency[len(frequency) - 1 - above[::-1].argmax(axis=0)]
    if np.all(low == low[0]) and np.all(high == high[0]):
        log(f"{label}: sampled -6 dB band = [{low[0]:.3f}, {high[0]:.3f}] MHz")
    else:
        log(f"{label}: sampled -6 dB band edges across nonzero traces: "
            f"lower {low.min():.3f}--{low.max():.3f} MHz, "
            f"upper {high.min():.3f}--{high.max():.3f} MHz")


def summary(*, domain=None, time_axis=None, ops=None, dt_data=None):
    if not logger.isEnabledFor(logging.INFO):
        return

    receive = (ops or {}).get("receive")
    transmit = (ops or {}).get("transmit")

    if domain is not None:
        dx = ", ".join(f"{v * 1e3:g}" for v in domain.dx_tuple)
        offsets = ", ".join(f"{v * 1e3:g}" for v in domain.offsets)
        slices = ", ".join(f"{a}:{n-b}" for n, (a, b) in zip(domain.N, domain.roi))
        log(f"Domain: N={domain.N}; dx=({dx}) mm; offsets=({offsets}) mm")
        log(f"PML: {domain.pml} grid points per side")
        log(f"ROI: {domain.roi_shape} grid points; full-grid slices [{slices}]")

    if time_axis is not None:
        log(f"Time: dt={time_axis.dt * 1e9:.6g} ns; {time_axis.Nt} updates; "
            f"duration={time_axis.Nt * time_axis.dt * 1e6:.6g} us "
            f"({time_axis.Nt + 1} samples including t=0)")
    if dt_data is not None:
        log(f"Data sampling: dt_data={dt_data * 1e9:.6g} ns")

    if transmit is not None:
        waveform = "shared" if transmit.shared_waveform else "element-specific"
        correction = "on" if transmit.source_kspace_correction else "off"
        log(f"Transmit: {transmit.source_mode}; {transmit.Nts} source samples; "
            f"{waveform} waveform; source k-space correction {correction}")
        if time_axis is not None:
            _log_band("Transmit", transmit.source, time_axis.dt)

    if receive is not None:
        log(f"Receive: {receive.count} elements ({type(receive).__name__})")

    if ops is not None:
        if "up" in ops:
            up = ops["up"]
            log(f"Upsampling: four-point cubic interpolation; {up.Ns} -> {up.Nd} samples")
        else:
            log("Upsampling: off")

        if "ETIR" in ops:
            response = ops["ETIR"]
            channels = 1 if response.h.ndim == 1 else response.h.shape[1]
            sharing = "shared" if channels == 1 else f"{channels} receiver-specific responses"
            log(f"ETIR: causal convolution; {response.K} samples; {sharing}")
            if dt_data is not None:
                _log_band("ETIR", response.h, dt_data)
        else:
            log("ETIR: off")

        if "filter" in ops:
            filter_op = ops["filter"]
            log(f"Temporal filter: {filter_op.n_fft}-point FFT")
            if dt_data is not None:
                _log_band("Temporal filter", filter_op.response, dt_data, n_fft=filter_op.n_fft)
        else:
            log("Temporal filter: off")
