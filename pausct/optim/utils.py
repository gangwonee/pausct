import numpy as np

def cal_chg_infnorm(x, xp, back=0):
    change = np.max(np.abs(x - xp))
    scale = np.max(np.abs(x - np.float32(back)))
    if scale == 0:
        return np.float32(0) if change == 0 else np.float32(np.inf)
    return change / scale
