"""Tournament odds (identical in KENYON and HOLDSCLAW): for every game day of every season, 10,000
simulations of the rest of the year, the same structure as SALAAM's CFP odds and DUNCAN's playoff sim.

1. Rest of the regular season from the ratings: p(home) = Phi(A * (R_h + E_h - R_a - E_a + hca)), hca 0
   on neutral courts; E ~ N(0, sigma) per team per simulation, sigma from the rating-error curve (how far
   ratings at that share of the season missed the rest of the regular season). Played games stand.
2. Conference tournaments: seeded by simulated conference record, sized like the conference's
   tournament that season (last season's while the current one hasn't started), top seeds get byes,
   neutral courts. The winner takes the automatic bid; a conference with no tournament gives it to its
   regular-season champion. Once a tournament is under way its real results stand and the teams still
   alive play on.
3. Selection and seeding: committee score = beta . standardized features (rating, wins, losses, wins
   over top-50 and top-100 teams, RPI), fit to every real field and seed line (research:
   power-rankings-research/ncaa-odds-2026-12); Gumbel noise; at-large spots go to the best eligible
   teams without an automatic bid (selection is k_sel times sharper than seeding, also fit). The field is
   seeded by S-curve (Ronjan's call for the alpha), First Four / opening round included.
4. The NCAA tournament on neutral courts, except the women's first two rounds at the top four seed
   lines' arenas in seasons where the real tournament did that. From Selection Sunday on, the real
   bracket (rebuilt from the tournament games) and real results.

Output per team per game day: tourney_odds (make the field), title_odds, proj (10th/50th/90th
percentile regular-season wins) and proj_games while regular-season games remain.

Past seasons are cached one file per season in tourney_cache/ (Actions cache, not git) under a
fingerprint of this file, the model file, the season's games and its ratings (rounded: the engine
isn't bit-reproducible). Each season is saved as soon as it finishes, so a run cut short keeps its
progress. The current season is recomputed every run."""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.special import ndtr

import config

N_SIMS = 10_000
CHUNK = 2_000
MODEL = 'data/tourney_model.json'
CACHE = 'tourney_cache'   # <season>.csv.gz + <season>.fp per finished season (Actions cache, not git)
COLS = ['season', 'date', 'team', 'tourney_odds', 'title_odds', 'proj', 'proj_games']
# Selection Sunday of the season in progress (set each year; past seasons come from the games)
SELECTION_SUNDAY = {2027: '2027-03-14'}

# Postseason bans (sanctions or self-imposed) on teams that would otherwise have been in the running.
# Kept by hand; schools moving up from Division II are handled by transition_years().
BANNED = {'men': {(1989, 'kansas'), (1991, 'kentucky'), (1991, 'missouri'), (1992, 'nevada-las-vegas'), (1993, 'syracuse'),
                  (2003, 'georgia'), (2015, 'syracuse'), (2016, 'louisville'), (2016, 'missouri'), (2016, 'southern-methodist')},
          'women': {(2021, 'ohio-state')}}


def transition_years(first, y):
    """Seasons a school moving up to Division I stays ineligible (measured from when promoted schools
    first made the field: 2 before 2000, then 3, 4 from 2011, 3 again from 2026)."""
    if first < 2000:
        return 2
    if first < 2011:
        return 3
    return 3 if y >= 2026 else 4


def field_size(y):
    if config.G == 'men':
        return 64 if y <= 2000 else 65 if y <= 2010 else 68
    return 68 if y >= 2022 else 64


def ct_detect(gy, conf_of, sel):
    """Each conference's tournament games: the longest run of conference games in the last 21 days
    before Selection Sunday where every loser plays no later conference game and games = teams - 1
    (one team left unbeaten). 99% recall and precision against labeled seasons."""
    gy = gy[gy.date >= pd.Timestamp(sel) - pd.Timedelta(days=21)]
    ch, ca = gy.home.map(conf_of), gy.away.map(conf_of)
    cg = gy[(ch == ca) & ch.notna()]
    out = {}
    for c, x in cg.groupby(ch[(ch == ca) & ch.notna()]):
        x = x.sort_values('date'); best = None
        for D in sorted(x.date.unique(), reverse=True):
            s = x[x.date >= D]
            loser = np.where(s.home_pts > s.away_pts, s.away, s.home)
            gone, ok = {}, True
            for dd, lo in zip(s.date, loser):
                if lo in gone:
                    ok = False; break
                gone[lo] = dd
            if ok:
                for dd, h, a in zip(s.date, s.home, s.away):
                    if (h in gone and dd > gone[h]) or (a in gone and dd > gone[a]):
                        ok = False
            if not ok:
                break
            if len(set(s.home) | set(s.away)) - len(s) == 1:
                best = set(s.index)
        if best and len(best) >= 2:
            out[c] = best
    return out


def bracket_tree(games):
    """The real NCAA bracket from its games: each game's two sides come from the previous game each
    team won (or the team itself). Node = ('g', left, right, date, home, away, home_pts, away_pts)."""
    last = {}
    node = None
    for x in games.sort_values('date').itertuples():
        node = ('g', last.get(x.home, x.home), last.get(x.away, x.away), x.date, x.home, x.away, x.home_pts, x.away_pts)
        if x.home_pts == x.home_pts:   # played
            last[x.home if x.home_pts > x.away_pts else x.away] = node
    return node


class Season:
    """One season's simulator. games: that season's D1-vs-D1 games (date Timestamp, home, away,
    home_pts, away_pts, neutral bool, type, ct bool), unplayed ones with NaN points."""

    def __init__(self, y, games, ratings, teams_y, sel, ct_size, auto_confs, elig, model, host_top16):
        self.y = y
        self.teams = list(teams_y.slug); self.ix = {s: i for i, s in enumerate(self.teams)}
        self.conf = teams_y.conf_abbr.to_numpy()
        g = games[games.home.isin(self.ix) & games.away.isin(self.ix)].copy()
        g['h'] = g.home.map(self.ix); g['a'] = g.away.map(self.ix)
        self.sel = pd.Timestamp(sel)
        pre = g[~g.type.isin(['NCAA', 'NIT', 'POST']) & (g.date <= self.sel)]
        self.reg = pre[~pre.ct].reset_index(drop=True)
        self.ctg = pre[pre.ct & pre.home_pts.notna()].reset_index(drop=True)
        self.ncaa = g[g.type == 'NCAA']
        self.first, self.last_reg = self.reg.date.min(), self.reg.date.max()
        self.ct_size = {c: n for c, n in ct_size.items() if c in auto_confs}
        self.n_auto = sum(1 for c in self.ct_size if (self.conf == c).any())
        self.n_field = field_size(y)
        self.elig = elig
        r = ratings[ratings.team.isin(self.ix)]
        self.rt = {pd.Timestamp(dd): x.set_index('team').rating for dd, x in r.groupby('date')}
        self.rdates = sorted(self.rt)
        self.hca = float(r.hca.iloc[-1]) if len(r) else 0.0
        self.A = model['A'][str(max(int(e) for e in model['A'] if int(e) <= y))]
        ks = sorted(model['curve'], key=float)
        self.curve = ([float(k) for k in ks] + [1.0], [model['curve'][k] for k in ks] + [0.0])
        self.comm = model['committee']
        self.host_top16 = host_top16
        # regular-season record pieces for Proj Record (games against non-D1 schools count, as played)
        self.proj_games = None

    def ratings_at(self, d):
        k = [x for x in self.rdates if x <= d]
        s = self.rt[k[-1] if k else self.rdates[0]]
        R = np.array([s.get(t, np.nan) for t in self.teams])
        return np.where(np.isnan(R), np.nanmin(R), R)

    def sigma(self, d):
        f = (pd.Timestamp(d) - self.first).days / max((self.last_reg - self.first).days, 1)
        return 0.0 if f >= 1 else float(np.interp(max(f, 0.0), *self.curve))

    def odds_at(self, d, n_sims=N_SIMS):
        T = len(self.teams)
        acc = {k: np.zeros(T) for k in ('field', 'title')}
        wins = []
        for c0 in range(0, n_sims, CHUNK):
            rng = np.random.default_rng([int(pd.Timestamp(d).strftime('%Y%m%d')), c0])
            res = self._chunk(pd.Timestamp(d), min(CHUNK, n_sims - c0), rng)
            for k in acc:
                acc[k] += res[k].sum(0)
            if res.get('W') is not None:
                wins.append(res['W'])
        out = {k: v / n_sims for k, v in acc.items()}
        out['W'] = np.concatenate(wins) if wins else None
        return out

    def _p(self, Rs, h, a, adv):
        return ndtr(self.A * (Rs[:, h] - Rs[:, a] + adv))

    def _chunk(self, d, n, rng):
        T = len(self.teams); R = self.ratings_at(d)
        if d >= self.sel:
            return self._real(d, n, rng, R)
        sd = self.sigma(d)
        E = rng.normal(0, sd, (n, T)) if sd > 0 else np.zeros((n, T))
        Rs = R[None, :] + E
        reg = self.reg
        done = (reg.date <= d).to_numpy() & reg.home_pts.notna().to_numpy()
        h = reg.h.to_numpy(); a = reg.a.to_numpy(); neu = reg.neutral.to_numpy()
        hw = np.empty((n, len(reg)), bool)
        hw[:, done] = (reg.home_pts > reg.away_pts).to_numpy()[done][None, :]
        rest = ~done
        if rest.any():
            p = self._p(Rs, h[rest], a[rest], np.where(neu[rest], 0, self.hca))
            hw[:, rest] = rng.random(p.shape) < p
        # played games are the same in every simulation: their sums are computed once; only the
        # unplayed games vary (float32 matrix products over those)
        hwd = (reg.home_pts > reg.away_pts).to_numpy()[done].astype(np.float32)
        hd, ad, hr, ar = h[done], a[done], h[rest], a[rest]
        cmd = (self.conf[hd] == self.conf[ad]).astype(np.float32); cmr = (self.conf[hr] == self.conf[ar]).astype(np.float32)
        Hr = np.zeros((len(hr), T), np.float32); Hr[np.arange(len(hr)), hr] = 1
        Ar = np.zeros((len(ar), T), np.float32); Ar[np.arange(len(ar)), ar] = 1
        hwr = hw[:, rest].astype(np.float32)
        W_reg = (np.bincount(hd, hwd, T) + np.bincount(ad, 1 - hwd, T))[None, :] + hwr @ Hr + (1 - hwr) @ Ar
        conf_g = np.bincount(h, (self.conf[h] == self.conf[a]).astype(float), T) + np.bincount(a, (self.conf[h] == self.conf[a]).astype(float), T)
        cw = (np.bincount(hd, hwd * cmd, T) + np.bincount(ad, (1 - hwd) * cmd, T))[None, :] + (hwr * cmr) @ Hr + ((1 - hwr) * cmr) @ Ar
        cpct = cw / np.maximum(conf_g, 1)
        G = dict(hd=hd, ad=ad, hwd=hwd, hr=hr, ar=ar, hwr=hwr, Hr=Hr, Ar=Ar)
        auto = np.zeros((n, T), bool)
        ct_games = []
        played_ct = self.ctg[self.ctg.date <= d]
        for c, size in self.ct_size.items():
            mem = np.where((self.conf == c) & self.elig)[0]
            if not len(mem):
                continue
            key = cpct[:, mem] + rng.random((n, len(mem))) * 1e-6 + Rs[:, mem] * 1e-9
            order = mem[np.argsort(-key, axis=1)]
            if size == 0:
                auto[np.arange(n), order[:, 0]] = True
                continue
            cg = played_ct[self.conf[played_ct.h] == c]
            if len(cg):   # under way: real participants and results, the teams still alive play on
                parts = set(cg.h) | set(cg.a)
                gone = set(np.where(cg.home_pts > cg.away_pts, cg.a, cg.h))
                alive = np.array([t for t in mem if t in parts and t not in gone])
                for x in cg.itertuples():
                    ct_games.append((np.full(n, x.h), np.full(n, x.a), np.full(n, x.home_pts > x.away_pts)))
                if not len(alive):
                    continue
                pos = np.argsort(np.argsort(-key, axis=1), axis=1)
                apos = pos[:, [int(np.where(mem == t)[0][0]) for t in alive]]
                seeded = alive[np.argsort(apos, axis=1)]
            else:
                seeded = order[:, :min(size, len(mem))]
            auto[np.arange(n), self._single_elim(seeded, Rs, rng, ct_games)] = True
        F = self._features(Rs, h, a, G, ct_games, W_reg)
        b = self.comm
        Z = sum(b['beta'][i] * (F[f] - b['mu'][i]) / b['sd'][i] for i, f in enumerate(b['feats']))
        Zsel = b['k_sel'] * Z + rng.gumbel(size=Z.shape)
        Z = Z + rng.gumbel(size=Z.shape)
        n_al = self.n_field - self.n_auto
        cand = np.where(auto | ~self.elig[None, :], -np.inf, Zsel)
        field = auto.copy()
        field[np.arange(n)[:, None], np.argsort(-cand, axis=1)[:, :n_al]] = True
        champ = self._tournament(Z, field, auto, Rs, rng)
        title = np.zeros((n, T), bool); title[np.arange(n), champ] = True
        return {'field': field, 'title': title, 'W': W_reg if rest.any() else None}

    def _single_elim(self, seeded, Rs, rng, sink):
        n, k = seeded.shape
        size = 1 << (k - 1).bit_length()
        S = np.full((n, size), -1)
        for pos, s in enumerate(self._order(size)):
            if s < k:
                S[:, pos] = seeded[:, s]
        while S.shape[1] > 1:
            L, Rr = S[:, 0::2], S[:, 1::2]
            both = (L >= 0) & (Rr >= 0)
            p = ndtr(self.A * (np.take_along_axis(Rs, np.maximum(L, 0), 1) - np.take_along_axis(Rs, np.maximum(Rr, 0), 1)))
            lw = np.where(Rr < 0, True, np.where(L < 0, False, rng.random(p.shape) < p))
            for j in range(L.shape[1]):
                m = both[:, j]
                if m.any():
                    sink.append((np.where(m, L[:, j], -1), np.where(m, Rr[:, j], -1), lw[:, j]))
            S = np.where(lw, L, Rr)
        return S[:, 0]

    @staticmethod
    def _order(size):
        o = [0]
        while len(o) < size:
            m = 2 * len(o) - 1
            o = [x for s in o for x in (s, m - s)]
        return o

    def _features(self, Rs, h, a, Gm, ct_games, W):
        n, T = Rs.shape
        # top-50 / top-100 by this simulation's ratings: compare with the 50th and 100th best rating
        top50 = Rs >= np.partition(Rs, T - 50, axis=1)[:, T - 50][:, None]
        top100 = Rs >= np.partition(Rs, T - 100, axis=1)[:, T - 100][:, None]
        M = np.zeros((T, T), np.float32); np.add.at(M, (h, a), 1); np.add.at(M, (a, h), 1)
        G = np.broadcast_to(np.bincount(h, minlength=T) + np.bincount(a, minlength=T), (n, T)).astype(float)
        # played games: wins matrix D[opp, team]; quality wins = (top-N indicator) @ D
        D = np.zeros((T, T), np.float32)
        hd, ad, hwd = Gm['hd'], Gm['ad'], Gm['hwd']
        np.add.at(D, (ad[hwd > 0], hd[hwd > 0]), 1); np.add.at(D, (hd[hwd == 0], ad[hwd == 0]), 1)
        hwr, Hr, Ar, hr, ar = Gm['hwr'], Gm['Hr'], Gm['Ar'], Gm['hr'], Gm['ar']
        t50 = top50.astype(np.float32) @ D + (hwr * top50[:, ar]) @ Hr + ((1 - hwr) * top50[:, hr]) @ Ar
        t100 = top100.astype(np.float32) @ D + (hwr * top100[:, ar]) @ Hr + ((1 - hwr) * top100[:, hr]) @ Ar
        W = W.copy()
        idx = np.arange(n)
        I, Hh, Aa, Ww = [], [], [], []
        for gh, ga, gw in ct_games:
            m = (gh >= 0) & (ga >= 0)
            if m.any():
                I.append(idx[m]); Hh.append(gh[m]); Aa.append(ga[m]); Ww.append(gw[m])

        def bc(rows, cols, w=None):
            return np.bincount(rows * T + cols, weights=w, minlength=n * T).reshape(n, T)
        has = bool(I)
        if has:
            I, Hh, Aa, Ww = (np.concatenate(v) for v in (I, Hh, Aa, Ww))
            win = np.where(Ww, Hh, Aa); los = np.where(Ww, Aa, Hh)
            W = W + bc(I, win); G = G + bc(I, Hh) + bc(I, Aa)
            t50 = t50 + bc(I, win, top50[I, los].astype(float))
            t100 = t100 + bc(I, win, top100[I, los].astype(float))
        WP = W / np.maximum(G, 1)
        deg = M.sum(1)[None, :] + (bc(I, Hh) + bc(I, Aa) if has else 0)

        def opp_avg(V):
            num = V @ M.T
            if has:
                num = num + bc(I, Hh, V[I, Aa]) + bc(I, Aa, V[I, Hh])
            return num / np.maximum(deg, 1)
        OWP = opp_avg(WP); OOWP = opp_avg(OWP)
        return {'rating': Rs, 'wins': W, 'losses': G - W, 'top50_w': t50, 'top100_w': t100,
                'rpi': 0.25 * WP + 0.5 * OWP + 0.25 * OOWP}

    # ------------------------------------------------------------------ NCAA tournament
    def _game(self, x, y, Rs, rng, adv=None):
        p = ndtr(self.A * (np.take_along_axis(Rs, np.maximum(x, 0)[:, None], 1)[:, 0]
                           - np.take_along_axis(Rs, np.maximum(y, 0)[:, None], 1)[:, 0] + (0 if adv is None else adv)))
        xw = np.where(y < 0, True, np.where(x < 0, False, rng.random(len(x)) < p))
        return np.where(xw, x, y)

    def _tournament(self, Z, field, auto, Rs, rng):
        n = Z.shape[0]; nf = self.n_field
        order = np.argsort(-np.where(field, Z, -np.inf), axis=1)[:, :nf]   # S-curve
        isauto = np.take_along_axis(auto, order, 1)
        E = np.full((n, 64, 2), -1)
        if nf == 64:
            E[:, :, 0] = order
        else:
            pos = np.broadcast_to(np.arange(nf), (n, nf))
            low_auto = np.sort(np.where(isauto, pos, -1), axis=1)[:, -(2 if nf == 65 else 4):]
            low_al = np.sort(np.where(~isauto, pos, -1), axis=1)[:, -4:] if nf == 68 else None
            pairs = [(low_auto[:, 0], low_auto[:, 1])]
            if nf == 68:
                pairs += [(low_auto[:, 2], low_auto[:, 3]), (low_al[:, 0], low_al[:, 1]), (low_al[:, 2], low_al[:, 3])]
            rows = np.arange(n)
            removed = np.zeros((n, nf), bool); partner = np.full((n, nf), -1)
            for p, q in pairs:   # a play-in pair takes the slot of its better team (lower position)
                better, worse = np.minimum(p, q), np.maximum(p, q)
                removed[rows, worse] = True; partner[rows, better] = worse
            keep = np.argsort(removed, axis=1, kind='stable')[:, :64]
            E[:, :, 0] = np.take_along_axis(order, keep, 1)
            pp = np.take_along_axis(partner, keep, 1)
            E[:, :, 1] = np.where(pp >= 0, np.take_along_axis(order, np.maximum(pp, 0), 1), -1)
        bo = [0, 15, 7, 8, 4, 11, 3, 12, 5, 10, 2, 13, 6, 9, 1, 14]
        regions = []
        for rgn in range(4):
            cols = []
            for line in bo:
                k = line * 4 + (rgn if line % 2 == 0 else 3 - rgn)   # snake across regions
                cols.append(self._game(E[:, k, 0], E[:, k, 1], Rs, rng))
            S = np.stack(cols, 1); lines = np.tile(bo, (n, 1)); rnd = 0
            while S.shape[1] > 1:
                L, Rr, ll, lr = S[:, 0::2], S[:, 1::2], lines[:, 0::2], lines[:, 1::2]
                nxt = np.empty_like(L); nl = np.empty_like(ll)
                for j in range(L.shape[1]):
                    adv = None
                    if self.host_top16 and rnd < 2:
                        adv = np.where(ll[:, j] < 4, self.hca, np.where(lr[:, j] < 4, -self.hca, 0.0))
                    w = self._game(L[:, j], Rr[:, j], Rs, rng, adv)
                    nxt[:, j] = w; nl[:, j] = np.where(w == L[:, j], ll[:, j], lr[:, j])
                S, lines, rnd = nxt, nl, rnd + 1
            regions.append(S[:, 0])
        return self._game(self._game(regions[0], regions[3], Rs, rng), self._game(regions[1], regions[2], Rs, rng), Rs, rng)

    def _real(self, d, n, rng, R):
        T = len(self.teams)
        field = np.zeros((n, T), bool); title = np.zeros((n, T), bool)
        if not len(self.ncaa):
            return {'field': field, 'title': title, 'W': None}
        for t in set(self.ncaa.home) | set(self.ncaa.away):
            field[:, self.ix[t]] = True
        Rs = np.broadcast_to(R, (n, T))

        def play(node):
            if isinstance(node, str):
                return np.full(n, self.ix.get(node, -1))
            _, l, r, date, hm, aw, hp, ap = node
            x, y = play(l), play(r)
            if date <= d and hp == hp:
                return np.full(n, self.ix.get(hm if hp > ap else aw, -1))
            return self._game(x, y, Rs, rng)
        champ = play(bracket_tree(self.ncaa))
        ok = champ >= 0
        title[np.arange(n)[ok], champ[ok]] = True
        return {'field': field, 'title': title, 'W': None}


# ---------------------------------------------------------------------------- per-season setup
def season_inputs(d, teams, r, y, sel, prev):
    """Everything a Season needs except the simulator itself. prev: last season's (ct_size, auto_confs)."""
    t = teams[(teams.season == y) & teams.d1].copy()
    conf_of = dict(zip(t.slug, t.conf_abbr))
    gy = d[d.season == y].copy()
    pre = gy[~gy.type.isin(['NCAA', 'NIT', 'POST']) & (gy.date <= pd.Timestamp(sel)) & gy.home_pts.notna()]
    det = set().union(*ct_detect(pre, conf_of, sel).values()) if len(pre) else set()
    labeled = gy.type.eq('CTOURN') & (gy.date >= pd.Timestamp(sel) - pd.Timedelta(days=21))
    gy['ct'] = gy.index.isin(det) | labeled
    ct_size = {}
    for c in sorted(set(t.conf_abbr)):
        if c in ('Ind', 'Independent'):
            continue
        k = int(((gy.ct) & (gy.home.map(conf_of) == c) & gy.home_pts.notna()).sum())
        ct_size[c] = min(k + 1, int((t.conf_abbr == c).sum())) if k else 0
    ncaa = gy[gy.type == 'NCAA']
    if len(ncaa):
        auto_confs = {conf_of.get(s) for s in set(ncaa.home) | set(ncaa.away)} - {None, 'Ind', 'Independent'}
    else:   # season in progress: last season's conferences with a bid and their tournament sizes
        auto_confs = set(c for c in prev[1] if c in ct_size) if prev else set(ct_size)
        if prev:
            members = t.conf_abbr.value_counts()
            for c in ct_size:
                if not ct_size[c] and prev[0].get(c):
                    ct_size[c] = min(prev[0][c], int(members.get(c, 0)))
    th = teams[teams.d1]
    first = th.groupby('slug').season.min(); y0 = int(first.min())
    elig = np.array([not ((y, s) in BANNED[config.G] or (first.get(s, y0) > y0 + 1 and y - first.get(s, y0) < transition_years(first.get(s, y0), y)))
                     for s in t.slug])
    r12 = ncaa.sort_values('date')
    days = r12.date.unique()
    host = False
    if config.G == 'women':
        if len(days):
            early = r12[r12.date <= days[min(3, len(days) - 1)]]
            host = bool((~early.neutral).mean() > 0.5)
        else:
            host = bool(prev[2]) if prev and len(prev) > 2 else True
    return t.reset_index(drop=True), gy, ct_size, auto_confs, elig, host


def _fingerprint(y, gy, ry):
    h = hashlib.sha1()
    for f in (__file__, MODEL):
        h.update(open(f, 'rb').read())
    h.update(gy[['date', 'home', 'away', 'home_pts', 'away_pts', 'type']].astype(str).to_csv(index=False).encode())
    h.update(ry[['date', 'team', 'rating']].assign(rating=ry.rating.round(3)).to_csv(index=False).encode())
    return h.hexdigest()


_JOB = {}


def _save(y, rows, fp):
    os.makedirs(CACHE, exist_ok=True)
    df = pd.DataFrame(rows, columns=COLS)
    q = pd.DataFrame(df.proj.apply(lambda v: v if isinstance(v, list) else [None] * 3).tolist(), columns=['p10', 'p50', 'p90'])
    df = pd.concat([df.drop(columns='proj'), q], axis=1)
    df.to_csv(f'{CACHE}/{y}.tmp.csv.gz', index=False)
    os.replace(f'{CACHE}/{y}.tmp.csv.gz', f'{CACHE}/{y}.csv.gz')
    open(f'{CACHE}/{y}.fp', 'w').write(fp)


def _load(y, fp):
    p = f'{CACHE}/{y}.csv.gz'
    if not (os.path.exists(p) and os.path.exists(f'{CACHE}/{y}.fp') and open(f'{CACHE}/{y}.fp').read() == fp):
        return None
    df = pd.read_csv(p)
    df['proj'] = [[int(a), int(b), int(c)] if a == a else None for a, b, c in zip(df.p10, df.p50, df.p90)]
    return df[COLS]


def _run(J):
    y = J['y']
    S = Season(y, J['games'], J['ratings'], J['teams'], J['sel'], J['ct_size'], J['auto_confs'], J['elig'], J['model'], J['host'])
    rows = []
    nd = J['allreg'][~J['allreg'].d1]   # games against non-D1 schools: count as played, unplayed ones as wins
    for ds in J['dates']:
        d = pd.Timestamp(ds)
        if d < S.first:
            continue
        o = S.odds_at(ds)
        W = o['W']
        if W is not None:
            past = nd[(nd.date <= d) & nd.played]
            extra = (past[past.w].groupby('team').size().reindex(S.teams).fillna(0)
                     + nd[nd.date > d].groupby('team').size().reindex(S.teams).fillna(0)).to_numpy()
            q = np.quantile(W + extra[None, :], [0.1, 0.5, 0.9], axis=0, method='inverted_cdf').astype(int)
        for i, t in enumerate(S.teams):
            row = [y, ds, t, round(float(o['field'][i]), 4), round(float(o['title'][i]), 4), None, None]
            if W is not None:
                row[5] = q[:, i].tolist(); row[6] = int(J['n_games'].get(t, 0))
            rows.append(row)
    if J.get('save'):
        _save(y, rows, J['fp'])
    return rows


def compute(d, teams, r, kd, cur):
    """d: ratings.load_games() games; teams: load_teams(); r: ratings.csv.gz; kd: key_dates().
    Returns a DataFrame (season, date, team, tourney_odds, title_odds, proj, proj_games)."""
    model = json.load(open(MODEL))
    d = d.copy()
    d['date'] = pd.to_datetime(d.date)
    if os.path.exists('data/schedule_current.csv'):   # the season in progress: games still to play
        s = pd.read_csv('data/schedule_current.csv')
        if len(s):
            s['date'] = pd.to_datetime(s.date); s['neutral'] = s.neutral.astype(str).str.lower().eq('true')
            s = s[~s.espn_id.isin(d.espn_id)] if 'espn_id' in d else s
            d = pd.concat([d, s.assign(home_pts=np.nan, away_pts=np.nan)], ignore_index=True)
    r = r.copy()
    out, todo = [], []
    prev = None
    for y in sorted(kd):
        sel = kd[y]['sel'] or SELECTION_SUNDAY.get(y)
        if not sel:
            continue
        t, gy, ct_size, auto_confs, elig, host = season_inputs(d, teams, r, y, sel, prev)
        prev = (ct_size, auto_confs, host)
        ry = r[r.season == y]
        last = kd[y]['final'] or str(ry.date.max())
        dates = sorted(x for x in ry.date.unique() if x <= last)
        fp = _fingerprint(y, gy, ry)
        hit = _load(y, fp) if y != cur else None
        if hit is not None:
            out.append(hit); continue
        ag = []
        for me, op, mp, opp in (('home', 'away', 'home_pts', 'away_pts'), ('away', 'home', 'away_pts', 'home_pts')):
            x = gy[~gy.type.isin(['NCAA', 'NIT', 'POST']) & ~gy.ct & (gy.date <= pd.Timestamp(sel))]
            ag.append(pd.DataFrame({'date': x.date, 'team': x[me], 'w': x[mp] > x[opp], 'played': x[mp].notna(),
                                    'd1': x[op].isin(set(t.slug))}))
        allreg = pd.concat(ag)
        _JOB[y] = dict(y=y, fp=fp, save=y != cur, games=gy, ratings=ry, teams=t, sel=sel, ct_size=ct_size, auto_confs=auto_confs, elig=elig,
                       model=model, host=host, dates=dates, allreg=allreg[allreg.team.isin(set(t.slug))],
                       n_games=allreg.groupby('team').size().to_dict())
        todo.append(y)
    if todo:
        workers = min(len(todo), os.cpu_count() or 1)
        if workers > 1:
            import multiprocessing as mp   # spawn: forking a process that holds numpy can hang (macOS)
            for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
                os.environ[v] = '1'   # one thread per worker: the workers are the parallelism
            with mp.get_context('spawn').Pool(workers) as p:
                res = list(p.imap_unordered(_run, [_JOB[y] for y in sorted(todo, key=lambda y: -len(_JOB[y]['dates']))], chunksize=1))
        else:
            res = [_run(_JOB[y]) for y in todo]
        for rows in res:
            out.append(pd.DataFrame(rows, columns=COLS))
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COLS)
    print(f'tourney odds: {len(todo)} seasons simulated, {len(kd) - len(todo)} from cache')
    return res
