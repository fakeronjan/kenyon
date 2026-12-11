"""Ratings after every game day: ratings.csv.gz (date, season, team, rating, rating_o, rating_d).

Past seasons come from the cached file when it was built from the same engine and the same
past games (fingerprint in ratings.fp); otherwise everything is rebuilt. The current season is
always recomputed in full, which takes seconds. The cache lives in the Actions cache, not git."""
import hashlib
import os
import time

import numpy as np
import pandas as pd

import config
from engine import NON_D1, Solver, solve_od

OUT, FP = 'ratings.csv.gz', 'ratings.fp'


def load_teams():
    h = pd.read_csv('data/teams_hist.csv')
    c = pd.read_csv('data/teams_current.csv')
    return pd.concat([h, c[~c.season.isin(h.season)]], ignore_index=True)


def load_games(teams):
    h = pd.read_csv('data/games_hist.csv.gz', low_memory=False)
    c = pd.read_csv('data/games_current.csv')
    d = pd.concat([h, c[~c.season.isin(h.season)]], ignore_index=True)
    d1 = set(zip(teams.season[teams.d1], teams.slug[teams.d1]))
    for s in ('home', 'away'):   # schools not in D1 that season play as the pooled non-D1 opponent
        keep = [(y, t) in d1 for y, t in zip(d.season, d[s])]
        d[s] = d[s].where(keep, NON_D1)
    d = d[~((d.home == NON_D1) & (d.away == NON_D1))].copy()
    d['date'] = pd.to_datetime(d['date'])
    d['neutral'] = d['neutral'].astype(str).str.lower().eq('true')
    d = d.sort_values(['date', 'home', 'away']).reset_index(drop=True)
    days = np.sort(d['date'].unique())
    d['day'] = np.searchsorted(days, d['date'].values)
    return d, days


def fingerprint():
    h = hashlib.sha1()
    for f in ('engine.py', 'ratings.py', 'data/games_hist.csv.gz', 'data/teams_hist.csv'):
        h.update(open(f, 'rb').read())
    h.update(repr((config.WINDOW, config.CAP, config.RIDGE_LAM)).encode())
    return h.hexdigest()[:16]


def main():
    t0 = time.time()
    teams = load_teams()
    d, days = load_games(teams)
    cur = int(d.season.max())
    fp = fingerprint()
    old = None
    if os.path.exists(OUT) and os.path.exists(FP) and open(FP).read().strip() == fp:
        old = pd.read_csv(OUT)
        old = old[old.season < cur]
        print('cache hit: past seasons kept,', len(old), 'rows')
    first = cur if old is not None else int(d.season.min())
    conf = {}   # slug -> [(season, conference or None for independents)], for the mock games' conference pull
    for sl, se, cf in teams[teams.d1].sort_values('season')[['slug', 'season', 'conf']].itertuples(index=False):
        conf.setdefault(sl, []).append((int(se), None if pd.isna(cf) or str(cf).startswith('independent') else cf))
    s = Solver(d, window=config.WINDOW, cap=config.CAP, ridge_lam=config.RIDGE_LAM, conf=conf)
    d1 = teams[teams.d1].groupby('season').slug.apply(set).to_dict()
    day_season = d.groupby('day').season.first()
    frames = []
    for k in d.day[d.season >= first].unique():
        season = int(day_season[k])
        ids, r, hca = s.solve(k)
        _, O, D, _ = solve_od(s, k, hca)
        delta = (r - O - D) / 2
        names = np.array(s.teams)[ids]
        m = np.isin(names, list(d1[season]))
        frames.append(pd.DataFrame({'date': pd.Timestamp(days[k]).date().isoformat(), 'season': season, 'team': names[m],
                                    'rating': r[m].round(3), 'rating_o': (O + delta)[m].round(3),
                                    'rating_d': (D + delta)[m].round(3), 'hca': round(float(hca), 3)}))
    new = pd.concat(frames, ignore_index=True)
    out = pd.concat([old, new], ignore_index=True) if old is not None else new
    out.to_csv(OUT, index=False, compression={'method': 'gzip', 'mtime': 0})
    open(FP, 'w').write(fp)
    print(f'{config.MODEL}: {len(new)} rows computed for {first}-{cur}, {len(out)} total, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
