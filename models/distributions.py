"""Independent implementation of paper equations 9, 12, and 14-20.

Parameter order: p_zero, p_moderate_given_nonzero, mu, s, xi, sigma.
Uses float64 internally for tail arithmetic; xi=0 uses its analytic limit.
"""

import math

import torch
from torch.nn import functional as F


def constrain(raw, ymax=250.0, eps=0.05, beta=10.0):
    p0, pm, mu, logs, axi, logsigma = raw.unbind(-1)
    s, sigma = logs.clamp(-20, 10).exp(), logsigma.clamp(-20, 10).exp()
    base = torch.expm1(axi.clamp(-20, 20)) * sigma / (ymax + eps)
    soft = (1 - eps) - F.softplus((1 - eps) - base, beta=beta)
    gate = (base / (1 - eps)).clamp(0, 1)
    xi = gate * soft + (1 - gate) * base
    return torch.stack((p0.sigmoid(), pm.sigmoid(), mu, s, xi, sigma), -1)


def _gpd_log_survival(z, xi, sigma):
    t = z.clamp_min(0) / sigma
    small = xi.abs() < 1e-5
    safe_xi = torch.where(small, torch.ones_like(xi), xi)
    support = 1 + xi * t
    regular = -torch.log1p((safe_xi * t).clamp_min(-1 + 1e-15)) / safe_xi
    expansion = -t + xi * t.square() / 2 - xi.square() * t.pow(3) / 3
    val = torch.where(small, expansion, regular)
    return torch.where(support > 0, val, torch.full_like(val, -torch.inf))


class Mixture:
    def __init__(self, params, threshold, hurdle=False):
        self.params = params.double()
        self.p0, self.pm, self.mu, self.s, self.xi, self.sigma = self.params.unbind(-1)
        self.u = torch.as_tensor(threshold, dtype=torch.float64, device=params.device)
        if torch.any(self.u <= 0):
            raise ValueError("Mixture threshold must be strictly positive.")
        self.hurdle = hurdle

    def _logcdf_ln(self, y):
        return torch.special.log_ndtr((y.clamp_min(1e-300).log() - self.mu) / self.s)

    def log_prob(self, y):
        y = y.double()
        missing = torch.isnan(y)
        y = torch.where(missing, torch.zeros_like(y), y)
        yy = y.clamp_min(1e-30)
        p0, pm = self.p0.clamp(1e-12, 1 - 1e-12), self.pm.clamp(1e-12, 1 - 1e-12)
        ln = (
            -yy.log()
            - self.s.log()
            - 0.5 * math.log(2 * math.pi)
            - 0.5 * ((yy.log() - self.mu) / self.s).square()
        )
        moderate = torch.log1p(-p0) + ln
        if not self.hurdle:
            moderate = moderate + pm.log() - self._logcdf_ln(self.u)
            z = (y - self.u).clamp_min(0)
            surv = _gpd_log_survival(z, self.xi, self.sigma)
            gp = -self.sigma.log() + (1 + self.xi) * surv
            extreme = torch.log1p(-p0) + torch.log1p(-pm) + gp
            moderate = torch.where(y > self.u, extreme, moderate)
        result = torch.where(y == 0, p0.log(), moderate)
        result = torch.where(y < 0, torch.full_like(result, -torch.inf), result)
        return torch.where(missing, torch.full_like(result, torch.nan), result)

    def mean(self):
        log_mean = self.mu + self.s.square() / 2
        if self.hurdle:
            return (1 - self.p0) * log_mean.exp()
        z = (self.u.log() - self.mu) / self.s
        truncated = (
            log_mean + torch.special.log_ndtr(z - self.s) - torch.special.log_ndtr(z)
        ).exp()
        return (1 - self.p0) * (
            self.pm * truncated + (1 - self.pm) * (self.u + self.sigma / (1 - self.xi))
        )

    def cdf(self, y):
        y = torch.as_tensor(y, dtype=torch.float64, device=self.params.device)
        ln_cdf = self._logcdf_ln(y).exp()
        if self.hurdle:
            result = self.p0 + (1 - self.p0) * ln_cdf
        else:
            lower = (
                self.p0
                + (1 - self.p0)
                * self.pm
                * (self._logcdf_ln(y) - self._logcdf_ln(self.u)).clamp_max(0).exp()
            )
            gp_cdf = -torch.expm1(_gpd_log_survival((y - self.u).clamp_min(0), self.xi, self.sigma))
            upper = self.p0 + (1 - self.p0) * (self.pm + (1 - self.pm) * gp_cdf)
            result = torch.where(y <= self.u, lower, upper)
        return torch.where(
            y < 0, torch.zeros_like(result), torch.where(y == 0, self.p0, result)
        ).clamp(0, 1)

    def probabilities(self, event_threshold=None):
        c = self.cdf(self.u if event_threshold is None else event_threshold)
        return torch.stack((self.p0, c - self.p0, 1 - c), -1)

    def icdf(self, q, iterations=80):
        q = torch.as_tensor(q, dtype=torch.float64, device=self.params.device)
        if torch.any((q <= 0) | (q >= 1)):
            raise ValueError("Use interior quantiles 0 < q < 1.")
        lo = torch.zeros_like(self.p0)
        hi = torch.ones_like(lo) * self.u
        for _ in range(80):
            hi = torch.where(self.cdf(hi) < q, hi * 2, hi)
        for _ in range(iterations):
            mid = (lo + hi) / 2
            below = self.cdf(mid) < q
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        return torch.where(q <= self.p0, torch.zeros_like(hi), (lo + hi) / 2)
