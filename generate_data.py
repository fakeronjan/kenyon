"""Site data for fakeronjan.com/<page> (Standings + Team Summary), from ratings.csv.gz and the games.

docs/data/
  seasons_index.json            {"seasons": [newest first], "updated": date}
  seasons/<year>.json           {"season", "snapshots": [{"date", "label"}]}   (oldest first)
  seasons/<year>/<date>.json    {"date", "label", "cols", "rows"}  one snapshot, rank order
  teams_index.json              [{"name", "slug", "display_name", "conference", "all_conferences", "historical_names"}]
  teams/<slug>.json             {"team", "display_name", "conference", "cols", "seasons": {year: [eor row, final row]}}
  teams/<slug>/<year>.json      {"season", "display_name", "conference", "cols", "rows"}  every row of one season
  current_standings.json        the latest snapshot

Tables are stored as "cols" (field names) + "rows" (arrays), so a field name isn't repeated on every
row; the page zips them back into objects. A team's current season is its own small file, so the
daily run rewrites ~360 small files rather than every team's whole history.

Snapshots: every game day of the current season. Past seasons keep one a week (the last game day of
each week, Sunday), Selection Sunday, and the final. Team rows: every game day the team played, plus
Selection Sunday ("eor") and the season's last day ("final")."""
import datetime as dt
import json
import os
import shutil

import numpy as np
import pandas as pd

import config
from engine import NON_D1
from ratings import load_games, load_teams

OUT = 'docs/data'


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, separators=(',', ':'))


def team_games(d, names):
    """One row per D1 team per game: running record and the last-game line."""
    rows = []
    for me, op, mp, opp, loc in (('home', 'away', 'home_pts', 'away_pts', 'vs.'), ('away', 'home', 'away_pts', 'home_pts', '@')):
        x = d[d[me] != NON_D1][['season', 'date', me, op, f'{op}_name', mp, opp, 'neutral']].copy()
        x.columns = ['season', 'date', 'team', 'opp', 'opp_raw', 'pf', 'pa', 'neutral']
        x['loc'] = np.where(x.neutral, 'vs. (N)', loc)
        rows.append(x)
    g = pd.concat(rows).sort_values(['season', 'team', 'date']).reset_index(drop=True)
    g['opp_name'] = [names.get((s, o), r) if o != NON_D1 else r for s, o, r in zip(g.season, g.opp, g.opp_raw)]
    g['w'] = (g.pf > g.pa).astype(int)
    g['W'] = g.groupby(['season', 'team']).w.cumsum()
    g['L'] = g.groupby(['season', 'team']).cumcount() + 1 - g.W
    g['record'] = g.W.astype(str) + '-' + g.L.astype(str)
    g['last_match'] = np.where(g.w == 1, 'W ', 'L ') + g.pf.astype(str) + '-' + g.pa.astype(str) + ' ' + g['loc'] + ' ' + g.opp_name
    g['date'] = g.date.dt.date.astype(str)
    # a team can play twice in a day only through data noise; keep its last line
    return g.drop_duplicates(['season', 'team', 'date'], keep='last')


def key_dates(d, cur):
    """Per season: snapshot dates with labels, plus the Selection Sunday and final dates."""
    out = {}
    for season, x in d.groupby('season'):
        days = sorted(x.date.dt.date.unique())
        ncaa = x[x.type == 'NCAA'].date.dt.date
        sel = None
        if len(ncaa):
            first = ncaa.min()
            sunday = first - dt.timedelta(days=(first.weekday() + 1) % 7 or 7)
            sel = max(dd for dd in days if dd <= sunday)
        done = season < cur or len(ncaa) and x[x.type == 'NCAA'].date.dt.date.max() == days[-1] and len(x[x.type == 'NCAA']) >= 63
        final = days[-1] if done else None
        if sel is None and season < cur:   # 2020: no tournament, so the season ends at its last game day
            sel = final
        if season == cur:
            snaps = list(days)
        else:
            weeks = {}
            for dd in days:
                weeks[dd + dt.timedelta(days=(6 - dd.weekday()))] = dd   # week ending Sunday -> its last game day
            snaps = sorted(set(weeks.values()) | {s for s in (sel, final) if s})
        labels = {}
        if sel:
            labels[sel] = 'Selection Sunday'
        if final:
            labels[final] = 'Final'
        out[season] = dict(snaps=[s.isoformat() for s in snaps], labels={k.isoformat(): v for k, v in labels.items()},
                           sel=sel.isoformat() if sel else None, final=final.isoformat() if final else None)
    return out


def main():
    teams = load_teams()
    d, _ = load_games(teams)
    cur = int(d.season.max())
    t1 = teams[teams.d1]
    names = dict(zip(zip(t1.season, t1.slug), t1.display_name))
    confs = dict(zip(zip(t1.season, t1.slug), t1.conf_abbr))
    r = pd.read_csv('ratings.csv.gz')
    first = int(d.season.min())   # the first season starts cold: its ratings show from January on
    r = r[(r.season > first) | (r.date >= f'{first}-01-01')]
    r['conference'] = [confs.get(k, '') for k in zip(r.season, r.team)]
    r['display_name'] = [names.get(k, '') for k in zip(r.season, r.team)]
    for c, k in (('rating', 'rank'), ('rating_o', 'rank_o'), ('rating_d', 'rank_d')):
        r[k] = r.groupby('date')[c].rank(ascending=False, method='min').astype(int)
    r['conf_rank'] = r.groupby(['date', 'conference']).rating.rank(ascending=False, method='min').astype(int)
    g = team_games(d, names)
    kd = key_dates(d, cur)

    # attach record + last game as of each rating date (the team's latest game on or before it)
    r = r.sort_values('date')
    g2 = g[['season', 'team', 'date', 'record', 'last_match']].rename(columns={'date': 'last_match_date'}).sort_values('last_match_date')
    r['_d'] = pd.to_datetime(r.date)
    g2['_d'] = pd.to_datetime(g2.last_match_date)
    r = pd.merge_asof(r, g2.drop(columns='season'), on='_d', by='team', direction='backward')
    r.loc[r.last_match_date.notna() & (r.last_match_date < (r.season - 1).astype(str) + '-07-01'), ['record', 'last_match', 'last_match_date']] = None
    r['record'] = r.record.fillna('0-0')
    r = r.drop(columns='_d')

    if os.path.exists(f'{OUT}/seasons'):
        shutil.rmtree(f'{OUT}/seasons')
    if os.path.exists(f'{OUT}/teams'):
        shutil.rmtree(f'{OUT}/teams')
    cols = ['rank', 'conf_rank', 'team', 'display_name', 'conference', 'rating', 'rating_o', 'rating_d', 'rank_o', 'rank_d',
            'record', 'last_match', 'last_match_date']
    by_date = dict(tuple(r.groupby('date')))
    latest = None
    for season in sorted(kd):
        k = kd[season]
        snaps = []
        for ds in k['snaps']:
            if ds not in by_date:
                continue
            x = by_date[ds].sort_values(['rank', 'team'])[cols]
            label = k['labels'].get(ds)
            recs = json.loads(x.to_json(orient='values'))
            dump(f'{OUT}/seasons/{season}/{ds}.json', {'date': ds, 'label': label, 'cols': cols, 'rows': recs})
            snaps.append({'date': ds, 'label': label})
            latest = (season, ds, label, recs)
        dump(f'{OUT}/seasons/{season}.json', {'season': season, 'snapshots': snaps})
    seasons = sorted(kd, reverse=True)
    updated = dt.date.today().isoformat()
    dump(f'{OUT}/seasons_index.json', {'seasons': seasons, 'updated': updated, 'model': config.MODEL,
                                       'first_date': d.date.min().date().isoformat(), 'last_date': d.date.max().date().isoformat(),
                                       'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
                                       'disrupted_seasons': config.DISRUPTED,
                                       'd1_only_records_through': config.D1_ONLY_RECORDS_THROUGH})
    dump(f'{OUT}/current_standings.json', {'updated': updated, 'season': latest[0], 'date': latest[1],
                                               'teams': [dict(zip(cols, v)) for v in latest[3]]})

    # Team Summary: rows on the team's game days + Selection Sunday + final
    play = set(zip(g.team, g.date))
    flag_dates = {}
    for season, k in kd.items():
        if k['sel']:
            flag_dates[k['sel']] = 'eor'
        if k['final']:
            flag_dates.setdefault(k['final'], 'final')
            if k['final'] == k['sel']:
                flag_dates[k['final']] = 'both'
    keep = [((t, ds) in play) or ds in flag_dates for t, ds in zip(r.team, r.date)]
    tr = r[keep].copy()
    tr['eor'] = [flag_dates.get(ds) in ('eor', 'both') for ds in tr.date]
    tr['final'] = [flag_dates.get(ds) in ('final', 'both') for ds in tr.date]
    tcols = ['date', 'rating', 'rating_o', 'rating_d', 'rank', 'rank_o', 'rank_d', 'conf_rank',
             'record', 'last_match', 'last_match_date', 'eor', 'final']
    for c in ('rating', 'rating_o', 'rating_d'):
        tr[c] = tr[c].round(2)
    index = []
    latest_t = t1.sort_values('season').groupby('slug').last()
    for slug, x in tr.groupby('team'):
        x = x.sort_values('date')
        summary = {}
        for s, y in x.groupby('season'):
            meta = {'display_name': names.get((s, slug), ''), 'conference': confs.get((s, slug), '')}
            dump(f'{OUT}/teams/{slug}/{s}.json', {'season': int(s), **meta, 'cols': tcols,
                                                  'rows': json.loads(y[tcols].to_json(orient='values'))})
            flagged = y[y.eor | y.final]
            if s == cur and not y.final.any():   # season in progress: its latest row stands in
                flagged = pd.concat([flagged, y.tail(1)]).drop_duplicates('date')
            summary[str(s)] = {**meta, 'rows': json.loads(flagged[tcols].to_json(orient='values'))}
        info = latest_t.loc[slug]
        hist_names = sorted({n for n in t1[t1.slug == slug].display_name if n != info.display_name})
        all_confs = list(dict.fromkeys(t1[t1.slug == slug].sort_values('season', ascending=False).conf_abbr))
        dump(f'{OUT}/teams/{slug}.json', {'team': slug, 'display_name': info.display_name, 'conference': info.conf_abbr,
                                          'cols': tcols, 'seasons': summary})
        index.append({'name': slug, 'slug': slug, 'display_name': info.display_name, 'conference': info.conf_abbr,
                      'all_conferences': all_confs, 'historical_names': hist_names, 'active': int(info.season) == cur})
    index.sort(key=lambda t: t['display_name'])
    dump(f'{OUT}/teams_index.json', index)
    print(f'{config.MODEL}: {len(seasons)} seasons, {sum(len(k["snaps"]) for k in kd.values())} snapshots, {len(index)} teams')


if __name__ == '__main__':
    main()
