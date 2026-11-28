import numpy as np
from .utils import cal_chg_infnorm


# Birgin, Martinez, and Raydan, "Nonmonotone Spectral Projected Gradient
# Methods on Convex Sets," SIAM J. Optim. 10(4), 1196-1211 (2000).
# https://doi.org/10.1137/S1052623497330963
class BB:
    def __init__(self, alpha_init=1, M=10, gamma=1e-4, prox=None, penalty=None,
                 tol_rel=1e-7, bg_val=0, max_backtrack=11):
        self.alpha_init = np.float32(alpha_init)
        self.M = M
        self.gamma = np.float32(gamma)
        self.prox = prox if prox is not None else lambda x, alpha: x
        self.penalty = penalty if penalty is not None else lambda x: np.float32(0)
        self.tol_rel = np.float32(tol_rel)
        self.bg_val = np.float32(bg_val)
        self.max_backtrack = max_backtrack

    def _inverse_rayleigh_quotient(self, x, xp, g, gp):
        s, r = x - xp, g - gp
        sr = np.sum(s * r)
        return np.sum(s * s) / sr if sr > 0 else self.alpha_init

    def _backtracking(self, eval_loss, x, g, alpha, losses, eval_trial=None):
        for alpha in (alpha, self.alpha_init):
            h = self.prox(x - alpha * g, alpha) - x
            if cal_chg_infnorm(x + h, x, self.bg_val) <= self.tol_rel:
                return x, losses[-1], 0
            delta = np.sum(h * g) + self.penalty(x + h) - self.penalty(x)
            if delta < 0:
                break
        else:
            raise RuntimeError("BB direction is not descending; check the gradient and proximal accuracy.")
        step = np.float32(1)
        for count in range(self.max_backtrack + 1):
            trial = x + step * h
            loss = eval_loss(trial) if eval_trial is None else eval_trial(trial, step)
            value = np.float32(loss) + self.penalty(trial)
            rhs = np.max(np.asarray(losses[-self.M:], np.float32) + self.gamma * step * delta)
            if np.isfinite(value) and value <= rhs:
                return trial, value, count
            step *= np.float32(0.5)
        raise RuntimeError("BB line search failed; the iterate was not changed.")

    def optimize(self, x, eval_loss, eval_grad, max_iter=100, callback=None, verbose=True,
                 eval_trial=None):
        x = np.array(x, dtype=np.float32, copy=True)
        gp, losses = None, []
        value = np.float32(eval_loss(x)) + self.penalty(x) if max_iter == 0 else None
        for it in range(max_iter):
            loss, g = eval_grad(x)
            g = np.asarray(g, dtype=np.float32)
            losses.append(np.float32(loss) + self.penalty(x))
            alpha = self.alpha_init if gp is None else self._inverse_rayleigh_quotient(x, xp, g, gp)
            xp = x
            x, value, count = self._backtracking(eval_loss, x, g, alpha, losses, eval_trial)
            change = cal_chg_infnorm(x, xp, self.bg_val)
            if verbose:
                print(f"iter: {it + 1}, objective: {value:.6e}, rel_chg: {change:.3e}, backtrack: {count}")
            if callback is not None:
                callback(it + 1, x, value)
            if change <= self.tol_rel:
                break
            gp = g.copy()
        return x, value


# Matthews et al., "Regularized Dual Averaging Image Reconstruction for
# Full-Wave Ultrasound Computed Tomography," IEEE TUFFC 64(5), 811-825 (2017).
# https://doi.org/10.1109/TUFFC.2017.2682061
class RDA:
    def __init__(self, gamma=64, alpha_max=1, prox=None, penalty=None,
                 bg_val=0, max_backtrack=8):
        self.gamma = np.float32(gamma)
        self.alpha_max = np.float32(alpha_max)
        self.prox = prox if prox is not None else lambda x, step: x
        self.penalty = penalty if penalty is not None else lambda x: np.float32(0)
        self.bg_val = np.float32(bg_val)
        self.max_backtrack = max_backtrack

    def _candidate(self, x0, grad_sum, weight_sum, g, alpha):
        weight_next = weight_sum + alpha
        grad_next = grad_sum + alpha * g
        step = self.gamma * weight_next
        trial = self.prox(x0 - self.gamma * grad_next, step)
        return trial, grad_next, weight_next

    def optimize(self, x, eval_loss, eval_grad, max_iter=200, callback=None,
                 verbose=True, sample=None):
        x0 = np.array(x, dtype=np.float32, copy=True)
        x = x0.copy()
        grad_sum, weight_sum = np.zeros_like(x), np.float32(0)
        value = None
        if max_iter == 0:
            args = () if sample is None else sample()
            return x, np.float32(eval_loss(x, *args)) + self.penalty(x)
        for it in range(max_iter):
            args = () if sample is None else sample()
            loss, g = eval_grad(x, *args)
            g = np.asarray(g, dtype=np.float32)
            value = np.float32(loss) + self.penalty(x)
            alpha = self.alpha_max
            for count in range(self.max_backtrack + 1):
                trial, g_next, w_next = self._candidate(x0, grad_sum, weight_sum, g, alpha)
                trial_value = np.float32(eval_loss(trial, *args)) + self.penalty(trial)
                if np.isfinite(trial_value) and trial_value < value:
                    break
                alpha *= np.float32(0.5)
            else:
                raise RuntimeError("RDA line search failed; the iterate and accumulated gradient were not changed.")
            change = cal_chg_infnorm(trial, x, self.bg_val)
            x, grad_sum, weight_sum, value = trial, g_next, w_next, trial_value
            if verbose:
                print(f"iter: {it + 1}, objective: {value:.6e}, rel_chg: {change:.3e}, backtrack: {count}")
            if callback is not None:
                callback(it + 1, x, value)
        return x, value
