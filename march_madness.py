"""March Madness tab (identical in KENYON and HOLDSCLAW): docs/data/tourney_odds/<season>.json, one snapshot
for Selection Sunday and every tournament game day after it, in DUNCAN's playoff_odds format (sports-nba.js
renders the same shape): each team's seed, region, entry round, ratings, the games it has played and has
set, and the chance to get past each round (the last is the title), from tourney_odds.py.

Rounds: First Four (Opening Round 2001-2010; none in a 64-team field), R64, R32, Sweet 16, Elite 8, Final
Four, NC. A round's games come from the bracket: a finished tournament's from its games (each game's sides
are the games its teams won before), the tournament in progress from ESPN's bracket (data/bracket_current.json).
Before Selection Sunday the tab shows the race, from the season snapshots (generate_data.py)."""
import json
import os

import pandas as pd

import tourney_odds

OUT = 'docs/data/tourney_odds'
NAMES = ['First Four', 'First Round', 'Second Round', 'Sweet 16', 'Elite Eight', 'Final Four', 'National Championship']
SHORT = ['First Four', 'R64', 'R32', 'Sweet 16', 'Elite 8', 'Final Four', 'NC']


def _rounds(field, y):
    """(names, short, first round index): index 0 is the play-in round, which a 64-team field doesn't have."""
    names, short = list(NAMES), list(SHORT)
    if field == 64:
        return names[1:], short[1:], 1
    if field == 65 or y <= 2010:
        names[0] = short[0] = 'Opening Round'
    return names, short, 0


def _games_from_tree(ncaa):
    """[(round index 0-6, date, home, away, home_pts, away_pts)] of a tournament from its games."""
    out = []

    def walk(node, depth):
        if isinstance(node, str):
            return
        _, l, r, date, hm, aw, hp, ap = node
        walk(l, depth + 1); walk(r, depth + 1)
        out.append((6 - depth, pd.Timestamp(date), hm, aw, hp, ap))
    root = tourney_odds.bracket_tree(ncaa)
    if root is not None:
        walk(root, 0)
    return out


def _games_from_bracket(b, games):
    """The tournament in progress: ESPN's bracket games with their dates and scores (games and schedule)."""
    by_id = {int(x.espn_id): x for x in games.dropna(subset=['espn_id']).itertuples()}
    out = []
    for g in b['games']:
        x = by_id.get(g['espn_id']) if g['espn_id'] else None
        if x is not None:
            out.append((g['round'], pd.Timestamp(x.date), x.home, x.away, x.home_pts, x.away_pts))
        elif g['a']['team'] and g['b']['team']:
            out.append((g['round'], None, g['a']['team'], g['b']['team'], float('nan'), float('nan')))
    return out


def build(d, odds, r, kd, cur, name):
    """d: games plus this season's schedule (tourney_odds.with_schedule); odds: tourney_odds.compute()'s;
    r: the ratings rows (rating, rank, rating_o/_d, rank_o/_d by date and team); name(slug, season)."""
    seeds = json.load(open(tourney_odds.SEEDS)) if os.path.exists(tourney_odds.SEEDS) else {}
    regions = json.load(open('data/ncaa_regions.json')) if os.path.exists('data/ncaa_regions.json') else {}
    bracket = json.load(open('data/bracket_current.json')) if os.path.exists('data/bracket_current.json') else None
    os.makedirs(OUT, exist_ok=True)
    rt = r.set_index(['date', 'team'])
    od = odds.set_index(['date', 'team'])
    seasons = []
    for y in sorted(kd):
        sel = kd[y]['sel'] or tourney_odds.SELECTION_SUNDAY.get(y)
        sd = seeds.get(str(y)) or {}
        if y == cur and bracket and bracket.get('season') == y:
            sd = {s['team']: s['seed'] for g in bracket['games'] for s in (g['a'], g['b']) if s['team'] and s['seed']}
        if not sel or not sd:
            continue
        gy = d[d.season == y]
        ncaa = gy[gy.type == 'NCAA']
        games = _games_from_bracket(bracket, gy) if (y == cur and bracket and bracket.get('season') == y) else _games_from_tree(ncaa[ncaa.home_pts.notna()])
        names, short, k0 = _rounds(tourney_odds.field_size(y), y)
        enter = {}
        for rd, _, h, a, *_ in games:
            for t in (h, a):
                enter[t] = min(enter.get(t, 9), rd)
        rg = regions.get(str(y), {})
        # Selection Sunday, then each tournament game day (not the days between rounds)
        gdays = {str(g[1].date()) for g in games if g[1] is not None}
        dates = sorted(x for x in od.index.get_level_values(0).unique()
                       if sel <= x <= (kd[y]['final'] or '9999') and (x == sel or x in gdays))
        if not dates:
            continue
        snaps = []
        for ds in dates:
            D = pd.Timestamp(ds)
            series = {}
            for rd, gd, h, a, hp, ap in sorted(games, key=lambda g: (g[0], g[1] or pd.Timestamp.max)):
                done = gd is not None and gd <= D and hp == hp
                if gd is not None and gd > D:
                    # set once both teams' earlier games are done by D
                    prior = [g for g in games if g[0] < rd and (h in g[2:4] or a in g[2:4])]
                    if any(not (g[1] is not None and g[1] <= D and g[4] == g[4]) for g in prior):
                        continue
                for me, opp, mp, op in ((h, a, hp, ap), (a, h, ap, hp)):
                    x = {'round': short[rd - k0], 'opp': name(opp, y), 'w': int(done and mp > op), 'l': int(done and mp < op),
                         'best_of': 1, 'done': bool(done), 'won': bool(done and mp > op)}
                    if done:
                        x['score'] = f'{int(mp)}-{int(op)}'
                    series.setdefault(me, []).append(x)
            teams = []
            for t, seed in sd.items():
                if (ds, t) not in od.index or (ds, t) not in rt.index:
                    continue
                o = od.loc[(ds, t)]; q = rt.loc[(ds, t)]
                # past each round: adv_k = reached level k (1 the round of 64 ... 6 the final), then the title
                adv = [float(o[f'adv_{k}']) for k in range(k0 + 1, 7)] + [float(o['title_odds'])]
                ser = series.get(t, [])
                teams.append({
                    'team': name(t, y), 'slug': t, 'seed': int(seed), 'region': rg.get(t, ''),
                    'enter': int(enter.get(t, k0)) - k0 + 1,
                    'rating': round(float(q['rating']), 2), 'rank': int(q['rank']),
                    'rating_o': round(float(q['rating_o']), 2), 'rank_o': int(q['rank_o']),
                    'rating_d': round(float(q['rating_d']), 2), 'rank_d': int(q['rank_d']),
                    'adv': [round(v, 4) for v in adv],
                    'eliminated': any(x['done'] and not x['won'] for x in ser),
                    'series': ser,
                })
            played = [g for g in games if g[1] is not None and g[1] <= D and g[4] == g[4]]
            live = [g for g in games if not (g[1] is not None and g[1] <= D and g[4] == g[4])]
            if any(t['adv'][-1] >= 1.0 for t in teams):
                stage = 'Champion'
            elif not played:
                stage = 'Selection Sunday'
            else:
                stage = names[(min(g[0] for g in live) if live else max(g[0] for g in played)) - k0]
            day = [g for g in played if g[1] == D]
            snaps.append({'date': ds, 'stage': stage, 'n_sims': tourney_odds.N_SIMS,
                          'results': [{'home': name(h, y), 'away': name(a, y), 'hp': int(hp), 'vp': int(ap)} for _, _, h, a, hp, ap in day],
                          'teams': teams})
        doc = {'season': y, 'field': tourney_odds.field_size(y), 'selection': sel, 'rounds': names, 'rounds_short': short, 'snapshots': snaps}
        with open(f'{OUT}/{y}.json', 'w') as f:
            json.dump(doc, f, separators=(',', ':'))
        seasons.append(y)
    with open(f'{OUT}/index.json', 'w') as f:
        json.dump({'n_sims': tourney_odds.N_SIMS, 'current_season': int(cur), 'seasons': sorted(seasons, reverse=True),
                   'field': {str(y): tourney_odds.field_size(y) for y in kd},
                   'selection': {str(y): kd[y]['sel'] or tourney_odds.SELECTION_SUNDAY.get(y) for y in kd}}, f)
    print(f'  march madness: {len(seasons)} seasons')
