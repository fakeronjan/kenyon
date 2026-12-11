"""KENYON (men) / HOLDSCLAW (women) engine: the fakeronjan WLS solver
on college basketball, one snapshot per game day.

Each snapshot solves  min sum_i w_i (r_home - r_away + h*home_i - y_i)^2
with sum(r) = 0 over D1 teams, where y is the home margin clipped at +-cap,
home_i is 1 unless the game is at a neutral site, and w_i is the recency
weight (linear over the window, older games lighter, the fleet's rolling
window: last season's games carry full weight for their place in the window
and roll off as new games come in). Every non-D1 opponent is pooled into one
"NON-D1" node that is outside the zero-sum (SALAAM's FCS pattern).

Mock games (2026-12, the fleet's shortened-season damping): each solve adds
ridge_lam mock games per D1 team that pull it toward its own conference's
average in the window (r_i - mean of i's conference = 0), not toward zero, so
a team keeps about E/(E + ridge_lam) of its distance from its conference
average (E = its recency-weighted games in the window), while conference
levels stay where the cross-conference games put them (ZIDANE's league pull).
Conference = the team's conference this season (latest one at or before it);
independents are pulled toward zero; the NON-D1 node gets no pull.

The window is counted in game days (days with at least one game), one fixed
length for every season (DUNCAN's lesson: shrinking windows in short seasons
inflate hot starts). h is either fixed or fit inside the solve.

solve_od splits each rating into offense and defense the fleet way (DUNCAN _solve_wls_od): two rows
per game, O_home - D_away = home_pts - mu - h/2 and O_away - D_home = away_pts - mu + h/2, zero-sum
O and D, same weights. The caller shifts each team so O + D = rating exactly.
"""
import numpy as np
import pandas as pd

NON_D1 = 'NON-D1'


def conf_pull(s, ids, season):
    """ridge_lam * P'P for the teams ids, P r = r_i - mean(r over i's conference); P row = e_i for
    independents; 0 for the NON-D1 node. Added to the D1 block of the normal equations."""
    n = len(ids)
    P = np.eye(n)
    members = {}
    for j, t in enumerate(ids):
        if t == s.nd:
            P[j, j] = 0.0
            continue
        hist = [c for se, c in s.conf.get(s.teams[t], []) if se <= season]
        if hist and hist[-1] is not None:
            members.setdefault(hist[-1], []).append(j)
    for js in members.values():
        for j in js:
            P[j, js] -= 1.0 / len(js)
    return s.ridge_lam * (P.T @ P)


class Solver:
    def __init__(self, d, window=120, cap=30.0, hca=None, ridge_lam=0.0, conf=None):
        """conf: {slug: [(season, conference or None), ...]} in season order (None = independent)."""
        self.d, self.window, self.cap, self.hca = d, window, cap, hca
        self.ridge_lam, self.conf = ridge_lam, conf or {}
        teams = sorted(set(d.home) | set(d.away))
        self.teams = teams
        self.idx = {t: i for i, t in enumerate(teams)}
        self.h = d.home.map(self.idx).values
        self.a = d.away.map(self.idx).values
        self.y = np.clip((d.home_pts - d.away_pts).values.astype(float), -cap, cap)
        self.home = (~d.neutral.values).astype(float)
        self.hp = d.home_pts.values.astype(float)
        self.ap = d.away_pts.values.astype(float)
        self.day = d.day.values
        self.season = d.season.values
        self.nd = self.idx.get(NON_D1, -1)
        self.starts = np.searchsorted(self.day, np.arange(self.day.max() + 2))

    def solve(self, k):
        """Ratings after game day k (games on days k-window+1 .. k).
        Returns (team indices, ratings, hca)."""
        lo, hi = self.starts[max(0, k - self.window + 1)], self.starts[k + 1]
        h, a, y, hm = self.h[lo:hi], self.a[lo:hi], self.y[lo:hi], self.home[lo:hi]
        w = (self.day[lo:hi] - k + self.window) / self.window
        cur = self.season[hi - 1]
        ids = np.unique(np.concatenate([h, a]))
        pos = np.full(len(self.teams), -1)
        pos[ids] = np.arange(len(ids))
        hi_, ai_ = pos[h], pos[a]
        n = len(ids)
        fit_h = self.hca is None
        m = n + (1 if fit_h else 0)
        # normal equations of the weighted least squares, built directly
        A = np.zeros((m, m))
        b = np.zeros(m)
        np.add.at(A, (hi_, hi_), w)
        np.add.at(A, (ai_, ai_), w)
        np.add.at(A, (hi_, ai_), -w)
        np.add.at(A, (ai_, hi_), -w)
        yy = y if fit_h else y - self.hca * hm
        np.add.at(b, hi_, w * yy)
        np.add.at(b, ai_, -w * yy)
        if fit_h:
            np.add.at(A, (hi_, n), w * hm)
            np.add.at(A, (ai_, n), -w * hm)
            A[n, :n] = A[:n, n]
            A[n, n] = (w * hm * hm).sum()
            b[n] = (w * hm * y).sum()
        if self.ridge_lam > 0:   # mock games: pull toward the conference average
            A[:n, :n] += conf_pull(self, ids, int(cur))
        # zero-sum over D1 teams, as a Lagrange row
        c = np.zeros(m)
        c[:n] = 1.0
        if self.nd in ids:
            c[pos[self.nd]] = 0.0
        K = np.zeros((m + 1, m + 1))
        K[:m, :m] = A
        K[m, :m] = K[:m, m] = c
        rhs = np.append(b, 0.0)
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
        return ids, sol[:n], (sol[n] if fit_h else self.hca)


def solve_od(s, k, hca):
    lo, hi = s.starts[max(0, k - s.window + 1)], s.starts[k + 1]
    h, a, hm = s.h[lo:hi], s.a[lo:hi], s.home[lo:hi]
    hp, ap = s.hp[lo:hi], s.ap[lo:hi]
    w = (s.day[lo:hi] - k + s.window) / s.window
    ids = np.unique(np.concatenate([h, a]))
    pos = np.full(len(s.teams), -1); pos[ids] = np.arange(len(ids))
    hi_, ai_ = pos[h], pos[a]
    n = len(ids)
    mu = (w * (hp + ap)).sum() / (2 * w.sum())
    m = 2 * n
    A = np.zeros((m, m)); b = np.zeros(m)
    for o, d, y in ((hi_, ai_, hp - mu - hca * hm / 2), (ai_, hi_, ap - mu + hca * hm / 2)):
        dd = n + d
        np.add.at(A, (o, o), w); np.add.at(A, (dd, dd), w)
        np.add.at(A, (o, dd), -w); np.add.at(A, (dd, o), -w)
        np.add.at(b, o, w * y); np.add.at(b, dd, -w * y)
    if s.ridge_lam > 0:   # mock games on offense and defense alike
        PP = conf_pull(s, ids, int(s.season[hi - 1]))
        A[:n, :n] += PP
        A[n:, n:] += PP
    C = np.zeros((2, m)); C[0, :n] = 1; C[1, n:] = 1
    if s.nd in ids:
        C[0, pos[s.nd]] = 0; C[1, n + pos[s.nd]] = 0
    K = np.zeros((m + 2, m + 2)); K[:m, :m] = A; K[m:, :m] = C; K[:m, m:] = C.T
    sol = np.linalg.lstsq(K, np.append(b, [0, 0]), rcond=None)[0]
    return ids, sol[:n], sol[n:m], mu
