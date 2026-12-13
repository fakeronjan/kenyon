"""Rivalries tab (docs/data/rivalries/), identical in KENYON and HOLDSCLAW: every pair of Division I schools
that has met. The college basketball port of DUNCAN's rivalries.py; same files and fields, so the page code
is shared in shape.

index.json           the current season's table ({cols, rows} tables throughout, as the page's other college data) (through the latest games), plus the seasons with a snapshot.
seasons/<S>.json     the table as of the end of season S (completed seasons; frozen once the season is over).
scores.json          each ranked pair's [Rivalry Score, rank] by season.
pairs/<A>__<B>.json  every meeting, chronological, with both teams' ranks going in and that game's Quality /
                     Stakes / Juice; postseason games carry their round. Written for pairs ranked in some season.

The fleet ruleset (Ronjan, 12/2026; the same as every site's rivalries.py, research:
power-rankings-research/rivalry-canvass-2026-12): a pair's regular-season meetings in a season are one event
(its best game), each NCAA tournament game is one event (3 through the Elite Eight, TITLE_W for the Final Four
and the national championship), conference-tournament games are regular-season meetings and the
tournament's final (a conference championship) is its own event at regular-season weight. NIT games count as
regular season. With tens of thousands of pairs, the season tables rank only pairs with MIN_MEETINGS or more
meetings in the 30-season window.

Ratings, as of season S, each put on 0-100 among the ranked pairs (weakest 0, median 50, strongest 100):
  Zeitgeist  recent seasons' meeting events at their weight, with their Juice, fading by half every
             Z_HALF_LIFE seasons.
  Legacy     the whole series: 2 ln(1 + the sum of its events' weight x Quality / 50).
  Rivalry Score  BLEND_Z * Zeitgeist + (1 - BLEND_Z) * Legacy, rescaled the same way.
"""
import json
import math
import os

WINDOW = 30
MIN_MEETINGS = 10
SHRINK_K = 10
HIGH = 80
Z_HALF_LIFE = 2
Z_FLOOR = 0.01
BLEND_Z = 0.65
ONE_SCORE = 3           # one-possession game: final margin of 3 or fewer
BIG_ROUNDS = ('F4', 'F')
NCAA_CODE = {'First Four': 'FF', 'First Round': 'R64', 'Second Round': 'R32', 'Sweet 16': 'S16', 'Elite Eight': 'E8',
             'Final Four': 'F4', 'National Championship': 'F'}
OUT = 'docs/data/rivalries'


def _table(rows):
    """[dict] -> {cols, rows} (field names once, as the page's other college tables): the season tables
    and meeting lists are most of these files."""
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    return {'cols': cols, 'rows': [[r.get(k) for k in cols] for r in rows]}


def _write_if_changed(path, obj):
    s = json.dumps(obj, separators=(',', ':'))
    if os.path.exists(path):
        with open(path) as f:
            if f.read() == s:
                return False
    with open(path, 'w') as f:
        f.write(s)
    return True


def _round(post):
    """Daily Matchups postseason line -> round code (NCAA rounds; CT = conference tournament; NIT none)."""
    if not post:
        return None
    if post.startswith('NCAA Tournament'):
        return NCAA_CODE.get(post.split(' · ')[1])
    if ' Tournament · ' in post:
        return 'CTF' if post.endswith(' · Final') else 'CT'
    return None


def meetings_of(d, dm, d1):
    """{(a, b): [meeting]} for every D1-vs-D1 game played. d: games; dm: Daily Matchups {season: days};
    d1: {(season, slug)}."""
    metrics = {}
    for season, days in dm.items():
        for day in days:
            for m in day['games']:
                metrics[(day['date'], frozenset((m['home'], m['away'])))] = m
    out = {}
    g = d[d.home_pts.notna()]
    for season, date, h, a, hp, ap, neu in zip(g.season, g.date, g.home, g.away, g.home_pts, g.away_pts, g.neutral):
        season = int(season)
        if (season, h) not in d1 or (season, a) not in d1:
            continue
        ds = str(date)[:10]
        m = metrics.get((ds, frozenset((h, a))))
        row = {'season': season, 'date': ds, 'home': h, 'away': a, 'neutral': bool(neu),
               'home_pts': int(hp), 'away_pts': int(ap)}
        if m is not None:
            rd = _round(m.get('post'))
            if rd:
                row['round'] = rd
            if m.get('post'):
                row['post'] = m['post']
            row.update({'kickoff': m.get('kickoff'), 'home_rank': m.get('home_rank'), 'away_rank': m.get('away_rank'),
                        'home_record': m.get('home_record'), 'away_record': m.get('away_record'), 'p_home': m.get('p_home'),
                        'quality': m.get('quality'), 'stakes': m.get('stakes_score'), 'juice': m.get('juice'),
                        'odds': m.get('stakes')})
        out.setdefault(tuple(sorted((h, a))), []).append(row)
    for ms in out.values():
        ms.sort(key=lambda x: (x['date'], x['home']))
    return out


def _summarize(a, b, ms):
    def tally(rows):
        aw = bw = 0
        for x in rows:
            ap = x['home_pts'] if x['home'] == a else x['away_pts']
            bp = x['home_pts'] if x['home'] == b else x['away_pts']
            aw += ap > bp; bw += bp > ap
        return aw, bw
    aw, bw = tally(ms)
    post = [x for x in ms if x.get('round') in NCAA_CODE.values()]   # NCAA tournament games
    big = [x for x in post if x['round'] in BIG_ROUNDS]
    pw, pl = tally(post); fw, fl = tally(big)
    n = len(ms)
    streak_team, streak = None, 0
    for x in reversed(ms):
        w = x['home'] if x['home_pts'] > x['away_pts'] else x['away']
        if streak_team in (None, w):
            streak_team, streak = w, streak + 1
        else:
            break
    last = ms[-1]
    return {
        'a': a, 'b': b, 'slug': f'{a}__{b}',
        'games': n, 'record': f'{aw}-{bw}', 'a_w': aw, 'b_w': bw, 'ties': 0,
        'ps_games': len(post), 'ps_record': f'{pw}-{pl}', 'sb_games': len(big), 'sb_record': f'{fw}-{fl}',   # sb_* = Final Four / title game
        'first': ms[0]['season'], 'last': last['season'],
        'one_score': round(sum(abs(x['home_pts'] - x['away_pts']) <= ONE_SCORE for x in ms) / n, 3),
        'balance': round(1 - abs(aw - bw) / n, 3),
        'streak': {'team': streak_team, 'n': streak},
        'last_meeting': {k: last.get(k) for k in ('season', 'date', 'home', 'away', 'home_pts', 'away_pts', 'neutral', 'round')},
    }


# ── Fleet ruleset (Ronjan, 12/2026; research: power-rankings-research/rivalry-canvass-2026-12) ───────────
# The same rules on every site. A pair's regular-season meetings in a season are one event (its best game);
# each postseason matchup (a series or a single game) is one event at its round's weight; a conference
# championship is its own event at regular-season weight. Weights: 1 regular season, 3 playoff round,
# TITLE_W national semifinal or final. An event's Legacy value is its weight x its best game's Quality / 50
# (no Quality yet = 50); its Zeitgeist value is its weight x (F_BASE + F_JUICE x the best game's high-Juice
# share). Legacy = 2 ln(1 + the sum of the pair's event values through S); Zeitgeist = the event values
# fading by half every Z_HALF_LIFE seasons. No balance factor: Quality already says how competitive the
# games were.
TITLE_W = 8
F_BASE, F_JUICE = 0.125, 1.0


def _fleet_scores(ms, S):
    """(Legacy raw, Zeitgeist raw) for one pair's meetings through season S."""
    by = {}
    for x in ms:
        by.setdefault(x['season'], []).append(x)
    leg = zt = 0.0
    for season, xs in by.items():
        ev = {}
        for x in xs:
            w, k = _level(x)
            ev.setdefault(k, (w, []))[1].append(x)
        leg += sum(w * max(((x['quality'] if x.get('quality') is not None else 50) / 50) for x in g) for w, g in ev.values())
        d = 0.5 ** ((S - season) / Z_HALF_LIFE)
        if d >= Z_FLOOR:
            zt += d * sum(w * max(F_BASE + F_JUICE * (max(0.0, (x['juice'] - 50) / 50) if x.get('juice') is not None else 0.0) for x in g)
                          for w, g in ev.values())
    return 2 * math.log1p(leg), zt


def _level(x):
    """(weight, event) by round: conference-tournament games are regular-season meetings and its final (a
    conference championship) its own event at regular-season weight; NCAA tournament games through the Elite
    Eight 3; the Final Four and the national championship TITLE_W. NIT games count as regular season."""
    rd = x.get('round')
    if rd == 'CTF':
        return 1, 'cc'
    if rd in ('FF', 'R64', 'R32', 'S16', 'E8'):
        return 3, ('po', rd)
    if rd in ('F4', 'F'):
        return TITLE_W, ('po', rd)
    return 1, 'reg'


def season_table(meetings, S, name):
    """Every pair with MIN_MEETINGS+ meetings in the window ending S, as of the end of S."""
    lo = S - WINDOW + 1
    pool = {k: [] for k in ('quality', 'stakes', 'juice')}
    rows = []
    for (a, b), all_ms in meetings.items():
        if sum(1 for x in all_ms if lo <= x['season'] <= S) < MIN_MEETINGS:
            continue
        ms = [x for x in all_ms if x['season'] <= S]
        r = _summarize(a, b, ms)
        r['current_names'] = [name(a, S), name(b, S)]
        wsum = {k: 0.0 for k in pool}; wtot = {k: 0.0 for k in pool}; high = {k: 0 for k in pool}
        for x in ms:
            if x['season'] < lo:
                continue
            w = (x['season'] - lo + 1) / WINDOW
            for k in pool:
                v = x.get(k)
                if v is not None:
                    wsum[k] += w * v; wtot[k] += w; high[k] += v >= HIGH
                    pool[k].append((w, v))
        # Legacy: the whole series in game-equivalents through S: each game at its weight times its Quality / 50
        # (an average matchup counts as one game, two strong, even teams up to two; no Quality yet = average)
        r['_leg'], r['_zeit'] = _fleet_scores(ms, S)   # the fleet ruleset (below)
        r['_w'] = (wsum, wtot)
        for k in pool:
            r[f'{k}_high'] = high[k]
        rows.append(r)
    mean = {k: (sum(w * v for w, v in pool[k]) / sum(w for w, _ in pool[k]) if pool[k] else 50.0) for k in pool}

    def stretch(vals):
        v = sorted(vals.values())
        if not v:
            return {}
        n = len(v); med = (v[(n - 1) // 2] + v[n // 2]) / 2
        return {k: (50 + 50 * (x - med) / ((v[-1] - med) or 1) if x >= med else 50 * (x - v[0]) / ((med - v[0]) or 1))
                for k, x in vals.items()}
    z = stretch({r['slug']: r['_zeit'] for r in rows})
    lg = stretch({r['slug']: r['_leg'] for r in rows})
    blend = stretch({k: BLEND_Z * z[k] + (1 - BLEND_Z) * lg[k] for k in z})
    for r in rows:
        wsum, wtot = r.pop('_w')
        for k in pool:
            r[f'{k}_adj'] = round((wsum[k] + SHRINK_K * mean[k]) / (wtot[k] + SHRINK_K), 1)
        r.pop('_zeit'); r.pop('_leg')
        r['active'] = True
        r['score'] = int(round(blend[r['slug']])); r['zeitgeist'] = int(round(z[r['slug']])); r['legacy'] = int(round(lg[r['slug']]))
        r['raw'] = blend[r['slug']]
    rows.sort(key=lambda r: (-r['raw'], r['slug']))
    for i, r in enumerate(rows, 1):
        r['rank'] = i
        r.pop('raw')
    return rows


def build(d, dm, d1, name, cur, log=print):
    """Writes docs/data/rivalries/. name(slug, season) -> the school's name that season."""
    meetings = meetings_of(d, dm, d1)
    first = min(m[0]['season'] for m in meetings.values())
    upcoming = {}
    live = dm.get(cur, [])
    for day in live:
        for m in day['games']:
            if m.get('result'):
                continue
            k = tuple(sorted((m['home'], m['away'])))
            if k in upcoming:
                continue
            upcoming[k] = {'season': cur, 'date': day['date'], 'kickoff': m.get('kickoff'), 'home': m['home'], 'away': m['away'],
                           'neutral': bool(m.get('neutral')), 'p_home': m.get('p_home'), 'line': m.get('line'),
                           'quality': m.get('quality'), 'stakes': m.get('stakes_score'), 'juice': m.get('juice'),
                           'odds': m.get('stakes'), 'post': m.get('post')}
    os.makedirs(f'{OUT}/pairs', exist_ok=True)
    os.makedirs(f'{OUT}/seasons', exist_ok=True)
    changed, ranked_ever = 0, set()
    scores, seasons, prev_rank, current = {}, [], {}, None
    for S in range(first, cur + 1):
        rows = season_table(meetings, S, name)
        if not rows:
            continue
        for r in rows:
            r['prev_rank'] = prev_rank.get(r['slug'])
            scores.setdefault(r['slug'], {})[str(S)] = [r['score'], r['rank']]
            ranked_ever.add((r['a'], r['b']))
        prev_rank = {r['slug']: r['rank'] for r in rows}
        doc = {'season': S, 'complete': S < cur, 'window': [max(S - WINDOW + 1, first), S], 'pairs': rows}
        seasons.append(S)
        if S < cur:
            changed += _write_if_changed(f'{OUT}/seasons/{S}.json', {**doc, 'pairs': _table(rows)})
        else:
            current = doc
    written = set()
    for (a, b) in ranked_ever:
        ms = meetings[(a, b)]
        f = f'{a}__{b}.json'
        written.add(f)
        changed += _write_if_changed(f'{OUT}/pairs/{f}', {'a': a, 'b': b, 'slug': f'{a}__{b}', 'first': ms[0]['season'],
                                                            'names': {t: name(t, cur) for t in (a, b)},
                                                            'meetings': _table(ms), 'upcoming': upcoming.get((a, b))})
    for f in os.listdir(f'{OUT}/pairs'):
        if f.endswith('.json') and f not in written:
            os.remove(f'{OUT}/pairs/{f}'); changed += 1
    if current is not None:
        for r in current['pairs']:
            up = upcoming.get((r['a'], r['b']))
            if up:
                r['next'] = {k: up[k] for k in ('season', 'date', 'kickoff')}
        current.update({'seasons': sorted(seasons, reverse=True), 'current_season': cur, 'window_seasons': WINDOW,
                        'shrink_k': SHRINK_K, 'high': HIGH, 'min_meetings': MIN_MEETINGS,
                        'metrics_from': min(int(s) for s in dm) if dm else None})
        changed += _write_if_changed(f'{OUT}/index.json', {**current, 'pairs': _table(current['pairs'])})
    changed += _write_if_changed(f'{OUT}/scores.json', scores)
    log(f'  rivalries: {len(meetings)} pairs met, {len(ranked_ever)} ranked in some season, {changed} file(s) changed')
    return current, meetings, scores
