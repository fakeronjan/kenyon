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
each week, Sunday), the end of the regular season (Selection Sunday), and the end of the playoffs (the
NCAA final). Team rows: every game day the team played, plus
Selection Sunday ("eor") and the season's last day ("final")."""
import datetime as dt
import json
import os
import shutil

import numpy as np
import pandas as pd

import config
import daily_matchups
import march_madness
import rivalries
import tourney_odds
from engine import NON_D1
from ratings import load_games, load_teams

OUT = 'docs/data'


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, separators=(',', ':'))


def team_games(d, names, sel):
    """One row per D1 team per game: running record and the last-game line. The record also splits
    like the fleet's (SALAAM, DUNCAN): regular_record through the end of the regular season
    (Selection Sunday), playoff_record = the postseason after it (NCAA tournament, NIT and others)."""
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
    post = [sel.get(int(y)) is not None and str(dd.date()) > sel[int(y)] for y, dd in zip(g.season, g.date)]
    g['pw'] = g.w.where(post, 0)
    g['pg'] = pd.Series(post, index=g.index).astype(int)
    g['PW'] = g.groupby(['season', 'team']).pw.cumsum()
    g['PL'] = g.groupby(['season', 'team']).pg.cumsum() - g.PW
    g['regular_record'] = (g.W - g.PW).astype(str) + '-' + (g.L - g.PL).astype(str)
    g['playoff_record'] = g.PW.astype(str) + '-' + g.PL.astype(str)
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
        labels = {}   # SALAAM's form: the event, then the fleet label (the NCAA tournament is the playoffs)
        if sel:
            labels[sel] = 'Selection Sunday · End of regular season' if len(ncaa) else 'End of regular season'
        if final and len(ncaa):
            labels[final] = 'National Championship · End of playoffs'
        out[season] = dict(snaps=[s.isoformat() for s in snaps], labels={k.isoformat(): v for k, v in labels.items()},
                           sel=sel.isoformat() if sel else None, final=final.isoformat() if final else None)
    return out


def tourney_games(x):
    """One conference-season's conference games -> the index of its conference tournament: the
    longest run of game days at the end of the season that forms a single-elimination bracket
    (every loser is out, games = teams - 1, one team left unbeaten, at least 3 games, so a
    season's last game day alone never counts). Empty if there is none."""
    dates = sorted(x.date.unique(), reverse=True)
    found = []
    for k in range(1, len(dates) + 1):
        blk = x[x.date >= dates[k - 1]].sort_values('date')
        out = set()
        for r in blk.itertuples():
            if r.home in out or r.away in out:
                return found
            out.add(r.away if r.home_pts > r.away_pts else r.home)
        if len(blk) >= 3 and len(blk) == len(set(blk.home) | set(blk.away)) - 1 and len((set(blk.home) | set(blk.away)) - out) == 1:
            found = list(blk.index)
    return found


ROUNDS = {1: 'R64', 2: 'R32', 3: 'S16', 4: 'E8', 5: 'F4', 6: 'RU', 7: 'CH'}
# 2021 men: VCU's first-round game with Oregon was ruled a no-contest (COVID), so Oregon reached
# the Round of 32 without a game and VCU went out in the Round of 64 without one
NO_CONTEST = {('men', 2021): {'oregon': 1, 'virginia-commonwealth': 0}}


def tournament_rounds(d):
    """{(season, team): [(date, round code)]}: how far each team has gone in the NCAA tournament
    after each of its tournament games. Codes: FF = lost in the First Four, R64 ... E8 = reached
    that round (still alive, or lost there), F4 = reached the Final Four (a finalist stays F4 until
    the title game), RU = runner-up, CH = champion. First Four games are the ones before the
    main bracket's first day (the first day with 8+ games)."""
    out = {}
    for season, x in d[d.type == 'NCAA'].sort_values('date').groupby('season'):
        main_start = x.groupby('date').size().pipe(lambda c: c[c >= 8].index.min())
        nc = NO_CONTEST.get((config.G, int(season)), {})
        teams = (set(x.home) | set(x.away) | set(nc)) - {NON_D1}
        for t in teams:
            main = nc.get(t, 0)
            seq = [] if t not in nc else [(str(main_start.date()), 'R32' if nc[t] else 'R64')]
            for g in x[(x.home == t) | (x.away == t)].itertuples():
                won = (g.home_pts > g.away_pts) == (g.home == t)
                if g.date < main_start:
                    code = 'R64' if won else 'FF'
                else:
                    main += 1
                    code = ROUNDS[min(main + won, 7)]
                    if code == 'RU' and won:
                        code = 'F4'   # through the semifinal: a Final Four team until the title game
                seq.append((str(g.date.date()), code))
            out[(int(season), t)] = seq
    return out


def nit_rounds(d, sel):
    """{(season, team): [(date, code)]} for the NIT (the WNIT on the women's site), like
    tournament_rounds. The NIT is the bracket among postseason games after Selection Sunday that
    holds the games tagged NIT (the November "NIT Season Tip-Off" and similar fall before it), or
    in seasons without tags the biggest such bracket. A game's round is its distance from the
    final along the winners' path (0 = final, 1 = semifinal, 2 = quarterfinal); earlier rounds
    count up from the first (R1, R2, ...). Third-place and consolation games have no round.
    Codes: NIT-CH, NIT-RU, NIT-SF, NIT-QF, NIT-R1 ...: the round reached."""
    out = {}
    post = d[(d.type != 'NCAA') & (d.home != NON_D1) & (d.away != NON_D1)]
    for season, x in post.groupby('season'):
        if int(season) not in sel:
            continue
        x = x[x.date > pd.Timestamp(sel[int(season)])].sort_values('date')
        if not len(x):
            continue
        adj = {}
        for h, a in zip(x.home, x.away):
            adj.setdefault(h, set()).add(a); adj.setdefault(a, set()).add(h)
        comps, seen = [], set()
        for t in adj:
            if t in seen:
                continue
            c, st = set(), [t]
            while st:
                u = st.pop()
                if u not in c:
                    c.add(u); st += list(adj[u] - c)
            seen |= c
            comps.append(c)
        tagged = [c for c in comps if (x[x.home.isin(c)].type == 'NIT').any()]
        comp = max(tagged or comps, key=len)
        if len(comp) < 8:
            continue
        g = x[x.home.isin(comp)]
        win = {i: (h if hp > ap else a) for i, h, a, hp, ap in zip(g.index, g.home, g.away, g.home_pts, g.away_pts)}
        lose = {i: (a if w == h else h) for (i, w), h, a in zip(win.items(), g.home, g.away)}
        losses = {}
        for i in g.index:
            losses[lose[i]] = losses.get(lose[i], 0) + 1
        unbeaten = [t for t in comp if t not in losses]
        if len(unbeaten) != 1:
            continue   # not finished (or not a single-elimination bracket)
        champ = unbeaten[0]
        games_of = {t: [i for i in g.index if t in (g.at[i, 'home'], g.at[i, 'away'])] for t in comp}
        final = games_of[champ][-1]
        depth = {final: 0}

        def dep(i):
            if i in depth:
                return depth[i]
            depth[i] = None
            nxt = [j for j in games_of[win[i]] if g.at[j, 'date'] > g.at[i, 'date']]
            if nxt and dep(nxt[0]) is not None:
                depth[i] = dep(nxt[0]) + 1
            return depth[i]
        for i in g.index:
            dep(i)
        top = max(v for v in depth.values() if v is not None)

        def label(k):
            return {0: 'NIT-RU', 1: 'NIT-SF', 2: 'NIT-QF'}.get(k, f'NIT-R{top - k + 1}')
        for t in comp:
            seq = []
            for i in games_of[t]:
                k = depth[i]
                if k is None:
                    continue   # third-place or consolation game
                if win[i] == t:
                    code = 'NIT-CH' if k == 0 else label(max(k - 1, 1))
                else:
                    code = label(k)
                seq.append((str(g.at[i, 'date'].date()), code))
            if seq:
                out[(int(season), t)] = seq
    return out


def honors(d, teams, cur):
    """Season honors, the way SALAAM's are: NCAA tournament status and the conference title.

    ncaa: {season: {"champ", "ru", "apps"}}: champion and runner-up once the final is played
    (63+ tournament games and a last day with one game); apps = every team that played in it.
    conf_champs: {(season, team)}: the official regular-season title, the best conference record
    (win pct) in conference games, shared on ties. The current season crowns a conference only
    once its regular season is over: its tournament has started, or the NCAA tournament has.
    Older seasons don't tag conference-tournament games, so the bracket at the end of each
    conference's season is found by its shape (see tourney_games) and left out of the record."""
    ncaa = {}
    for season, x in d[d.type == 'NCAA'].groupby('season'):
        apps = (set(x.home) | set(x.away)) - {NON_D1}
        out = {'champ': None, 'ru': None, 'apps': apps}
        last = x[x.date == x.date.max()]
        if len(x) >= 63 and len(last) == 1:
            g = last.iloc[0]
            win = g.home_pts > g.away_pts
            out['champ'], out['ru'] = (g.home, g.away) if win else (g.away, g.home)
        ncaa[int(season)] = out
    t1 = teams[teams.d1 & teams.conf_abbr.notna() & (teams.conf_abbr != 'Ind') & (teams.conf_abbr != '')]
    conf = dict(zip(zip(t1.season, t1.slug), t1.conf_abbr))
    ch = d[(d.home != NON_D1) & (d.away != NON_D1) & d.type.isin(['REG', 'CTOURN'])].copy()
    ch['hc'] = [conf.get(k) for k in zip(ch.season, ch.home)]
    ch['ac'] = [conf.get(k) for k in zip(ch.season, ch.away)]
    ch = ch[ch.hc.notna() & (ch.hc == ch.ac)]
    # after Selection Sunday, two teams from one conference meet only in the NIT and other
    # postseason events, which older seasons tag as regular games
    first = d[d.type == 'NCAA'].groupby('season').date.min()
    sel = {s: f - pd.Timedelta(days=(f.weekday() + 1) % 7 or 7) for s, f in first.items()}
    sel[2020] = pd.Timestamp('2020-03-15')   # no tournament: the season stopped March 12
    ch = ch[[dd <= sel.get(s, dd) for s, dd in zip(ch.season, ch.date)]]
    ncaa_on = set(d.season[d.type == 'NCAA'])
    conf_champs = set()
    for (season, c), x in ch.groupby(['season', 'hc']):
        tagged = set(x.index[x.type == 'CTOURN'])
        if season == cur and not tagged and season not in ncaa_on:
            continue   # regular season still going (ESPN tags this season's tournament games)
        tourney = tagged | set(tourney_games(x))
        rs = x.drop(index=list(tourney))
        # two conference teams can also meet in a holiday tournament: a pair that met more often
        # than the conference's usual schedule loses its extra neutral-site games
        pair = [tuple(sorted(p)) for p in zip(rs.home, rs.away)]
        counts = pd.Series(pair).value_counts()
        if len(counts):
            usual = counts.mode().max()
            extra = []
            for pr, n in counts[counts > usual].items():
                ix = [i for i, q in zip(rs.index, pair) if q == pr]
                extra += [i for i in ix if rs.at[i, 'neutral']][:n - usual]
            rs = rs.drop(index=extra)
        rec = {}
        for r in rs.itertuples():
            hw = r.home_pts > r.away_pts
            for t, w in ((r.home, hw), (r.away, not hw)):
                a = rec.setdefault(t, [0, 0]); a[0] += w; a[1] += 1
        if not rec:
            continue
        best = max(w / n for w, n in rec.values())
        conf_champs |= {(int(season), t) for t, (w, n) in rec.items() if w / n == best}
    return ncaa, conf_champs


# one name per conference across a rename (SALAAM keeps one key per conference too): the AAC
# became the "American Conference" in 2025, and Sports Reference / ESPN switch names with it
CONF_RENAMES = {'American': 'AAC'}

# ── Era-aware team names (SALAAM's NCAA_TEAM_DISPLAY_HISTORY, for basketball) ─────────────
# The sources' per-season names are mostly one name backfilled onto every season, plus ESPN
# spelling changes ("Redhawks" / "RedHawks", "UMass" / "Massachusetts"). So every season starts
# from the school's current name, and real renames are hand-curated here: slug -> list of
# (first season, last season, school, mascot); seasons are the year of the NCAA tournament
# (2005 = 2004-05). Mascot None keeps the current one. 'both' entries are school-wide renames;
# the rest are men's names only (the women's nickname histories aren't researched). Not
# guaranteed exhaustive.
ERA_NAMES = {
    'both': {
        'louisiana-lafayette': [(1900, 1999, 'Southwestern Louisiana', None)],
        'troy': [(1900, 2005, 'Troy State', None)],
        'north-texas': [(1900, 1988, 'North Texas State', None)],
        'missouri-state': [(1900, 2005, 'Southwest Missouri State', None)],
        'texas-state': [(1900, 2003, 'Southwest Texas State', None)],
        'iupui': [(1900, 2024, 'IUPUI', None)],
        'george-washington': [(1900, 2023, 'George Washington', 'Colonials')],
        'long-island-university': [(1900, 2019, 'LIU Brooklyn', 'Blackbirds')],
        'missouri-kansas-city': [(1900, 2019, 'UMKC', 'Kangaroos')],
        'north-dakota': [(1900, 2012, 'North Dakota', 'Fighting Sioux'), (2013, 2015, 'North Dakota', '')],
        'dixie-state': [(1900, 2022, 'Dixie State', None)],
        'new-orleans': [(1900, 2026, 'New Orleans', None)],
        'saint-francis-pa': [(1900, 2025, 'Saint Francis', 'Red Flash')],
        'texas-am-commerce': [(1900, 2024, 'Texas A&M-Commerce', None)],
        'albany-ny': [(1900, 2022, 'Albany', None)],
        'memphis': [(1900, 1994, 'Memphis State', None)],
        'central-florida': [(1900, 2007, 'UCF', 'Golden Knights')],
        'florida-international': [(1900, 2011, 'Florida International', 'Golden Panthers')],
    },
    'men': {
        'syracuse': [(1900, 2004, 'Syracuse', 'Orangemen')],
        'miami-oh': [(1900, 1997, 'Miami (OH)', 'Redskins')],
        'eastern-michigan': [(1900, 1991, 'Eastern Michigan', 'Hurons')],
        'louisiana-monroe': [(1900, 1999, 'Northeast Louisiana', 'Indians'), (2000, 2007, 'Louisiana-Monroe', 'Indians')],
        'arkansas-state': [(1900, 2008, 'Arkansas State', 'Indians')],
        'st-johns-ny': [(1900, 1994, "St. John's", 'Redmen')],
        'marquette': [(1900, 1994, 'Marquette', 'Warriors')],
        'southeast-missouri-state': [(1900, 2005, 'Southeast Missouri State', 'Indians')],
        'texas-pan-american': [(1900, 2015, 'Texas-Pan American', 'Broncs')],
    },
}
# Former Division I programs the sources name without a mascot ("School Mascot" like every other team)
FULL_NAMES = {
    'alliant-international': 'U.S. International Gulls', 'armstrong': 'Armstrong State Pirates',
    'augusta-state': 'Augusta State Jaguars', 'brooklyn': 'Brooklyn Kingsmen', 'hardin-simmons': 'Hardin-Simmons Cowboys',
    'northeastern-illinois': 'Northeastern Illinois Golden Eagles', 'oklahoma-city': 'Oklahoma City Chiefs',
    'utica': 'Utica Pioneers', 'west-texas-am': 'West Texas State Buffaloes', 'winston-salem': 'Winston-Salem State Rams',
}


def era_names(t1):
    """{(season, slug): display name}: the current name, or the curated era name."""
    last = t1.sort_values('season').groupby('slug').last()
    eras = {**ERA_NAMES['both'], **(ERA_NAMES['men'] if config.G == 'men' else {})}
    out = {}
    for s, slug in zip(t1.season, t1.slug):
        cur = FULL_NAMES.get(slug, last.loc[slug].display_name)
        school = last.loc[slug].school
        mascot = cur[len(school):].strip() if cur.startswith(school) else cur.split(' ', 1)[-1]
        name = cur
        for a, b, sch, m in eras.get(slug, []):
            if a <= s <= b:
                name = (sch + ' ' + (mascot if m is None else m)).strip()
        out[(int(s), slug)] = name
    return out


TEAM_FIELDS = ['team', 'display_name', 'conference', 'conference_champ', 'rating', 'rating_o', 'rating_d', 'rank', 'rank_o',
               'rank_d', 'conf_rank', 'record', 'regular_record', 'playoff_record']


def champions_and_goat(r, d, kd, ncaa):
    """champions.json and goat_*.json, SALAAM's shapes.

    champions.json {"NCAA": [{season, final_score, champion, runner_up, final_four: [team, team]}]}, newest
    first; teams as of the final (end of playoffs), title_count / runner_up_count all-time through that
    season (config.PRE_FINALS holds the finals before the data window). As DUNCAN's, for the League History
    lists: both finalists' ratings going into the final (*_pre, the last ratings before it) and the
    champion's at the end of the regular season (rating_rs, Selection Sunday).
    goat_ps(_o, _d).json: the top config.GOAT_CHAMPS champions at the end of the playoffs, by rating
    (offense, defense).
    goat_rs(_o, _d).json: the top 50 team-seasons at the end of the regular season (Selection Sunday).
    GOAT rows carry `finish`, the team's Tournament result that season."""
    by_date = {k: v.set_index('team') for k, v in r.groupby('date')}

    def team(row, slug):
        out = {k: row[k] for k in TEAM_FIELDS if k != 'team'}
        out['team'] = slug
        for k in ('rating', 'rating_o', 'rating_d'):
            out[k] = round(float(out[k]), 3)
        for k in ('rank', 'rank_o', 'rank_d', 'conf_rank'):
            out[k] = int(out[k])
        out['conference_champ'] = bool(out['conference_champ'])
        return out

    dates = sorted(by_date)

    def pre_fields(snap, slug):
        if snap is None or slug not in snap.index:
            return {}
        p = snap.loc[slug]
        return {'rating_pre': round(float(p['rating']), 3), 'rank_pre': int(p['rank']),
                'rating_o_pre': round(float(p['rating_o']), 3), 'rating_d_pre': round(float(p['rating_d']), 3),
                'rank_o_pre': int(p['rank_o']), 'rank_d_pre': int(p['rank_d']), 'playoff_record_pre': p['playoff_record']}

    entries, titles, runners = [], {}, {}
    for _, c, ru in config.PRE_FINALS:   # finals before the data window: counts are all-time
        titles[c] = titles.get(c, 0) + 1
        runners[ru] = runners.get(ru, 0) + 1
    cur = max(kd)
    for season in sorted(kd):
        n, k = ncaa.get(season, {}), kd[season]
        if season < cur and not n.get('champ'):
            entries.append({'season': int(season), 'no_series': True, 'champion': None, 'runner_up': None, 'final_four': []})
            continue   # 2020: no tournament (SAKIC's 2004-05 shape)
        if not n.get('champ') or not k.get('final') or k['final'] not in by_date:
            continue
        snap = by_date[k['final']]
        titles[n['champ']] = titles.get(n['champ'], 0) + 1
        runners[n['ru']] = runners.get(n['ru'], 0) + 1
        g = d[(d.season == season) & (d.type == 'NCAA')].sort_values('date').iloc[-1]
        hi, lo = sorted((int(g.home_pts), int(g.away_pts)), reverse=True)
        champ = team(snap.loc[n['champ']], n['champ']); champ['title_count'] = titles[n['champ']]
        sel_snap = by_date.get(k.get('sel'))   # title odds going into the tournament (DUNCAN's rs_title_odds)
        if sel_snap is not None and n['champ'] in sel_snap.index and sel_snap.loc[n['champ'], 'title_odds'] is not None:
            champ['rs_title_odds'] = float(sel_snap.loc[n['champ'], 'title_odds'])
            champ['rs_title_odds_rank'] = int(sel_snap.loc[n['champ'], 'title_odds_rank'])
        ru = team(snap.loc[n['ru']], n['ru']); ru['runner_up_count'] = runners[n['ru']]
        pre = by_date.get(max((x for x in dates if x < k['final']), default=None))
        champ.update(pre_fields(pre, n['champ'])); ru.update(pre_fields(pre, n['ru']))
        if sel_snap is not None and n['champ'] in sel_snap.index:
            champ['rating_rs'] = round(float(sel_snap.loc[n['champ'], 'rating']), 3)
        f4 = snap[snap.ncaa_round == 'F4']
        entries.append({'season': int(season), 'final_score': f'{hi}-{lo}', 'champion': champ, 'runner_up': ru,
                        'final_four': [{'team': t, 'display_name': f4.loc[t, 'display_name'], 'conference': f4.loc[t, 'conference']}
                                       for t in f4.sort_values('rating', ascending=False).index]})
    dump(f'{OUT}/champions.json', {'NCAA': entries[::-1]})

    def goat(rows, field, n=None):
        rows = sorted(rows, key=lambda x: -x[field])[:n] if n else sorted(rows, key=lambda x: -x[field])
        return [{**x, 'rank': i + 1} for i, x in enumerate(rows)]   # the all-time rank, not the season's
    finals = {s: by_date[k['final']] for s, k in kd.items() if k.get('final') in by_date}

    def season_rows(date_of, only=None):
        out = []
        for s, k in kd.items():
            ds = date_of(k)
            if not ds or ds not in by_date or (s == max(kd) and not k.get('final')):
                continue
            snap = by_date[ds]
            for slug, row in snap.iterrows():
                if only and slug != only.get(s):
                    continue
                x = team(row, slug)
                x['season'] = int(s)
                x['finish'] = finals[s].loc[slug, 'ncaa_round'] if s in finals and slug in finals[s].index else ''
                out.append(x)
        return out
    champs = {s: n['champ'] for s, n in ncaa.items() if n['champ']}
    ps = season_rows(lambda k: k.get('final'), champs)
    rs = season_rows(lambda k: k.get('sel'))
    for suffix, field in (('', 'rating'), ('_o', 'rating_o'), ('_d', 'rating_d')):
        dump(f'{OUT}/goat_ps{suffix}.json', goat(ps, field, config.GOAT_CHAMPS))
        dump(f'{OUT}/goat_rs{suffix}.json', goat(rs, field, 50))


def main():
    teams = load_teams()
    teams['conf_abbr'] = teams.conf_abbr.replace(CONF_RENAMES)
    d, _ = load_games(teams)
    cur = int(d.season.max())
    t1 = teams[teams.d1]
    names = era_names(t1)
    confs = dict(zip(zip(t1.season, t1.slug), t1.conf_abbr))
    r = pd.read_csv('ratings.csv.gz')
    first = int(d.season.min())   # the first season starts cold: its ratings show from January on
    r = r[(r.season > first) | (r.date >= f'{first}-01-01')]
    r['conference'] = [confs.get(k, '') for k in zip(r.season, r.team)]
    r['display_name'] = [names.get(k, '') for k in zip(r.season, r.team)]
    for c, k in (('rating', 'rank'), ('rating_o', 'rank_o'), ('rating_d', 'rank_d')):
        r[k] = r.groupby('date')[c].rank(ascending=False, method='min').astype(int)
    r['conf_rank'] = r.groupby(['date', 'conference']).rating.rank(ascending=False, method='min').astype(int)
    kd = key_dates(d, cur)
    g = team_games(d, names, {s: k['sel'] for s, k in kd.items() if k['sel']})
    ncaa, conf_champs = honors(d, teams, cur)

    def ncaa_status(season, team):
        n = ncaa.get(int(season))
        return 2 if n and team == n['champ'] else 1 if n and team == n['ru'] else 0
    r['conference_champ'] = [(int(s), t) in conf_champs for s, t in zip(r.season, r.team)]
    r['ncaa_status'] = [ncaa_status(s, t) for s, t in zip(r.season, r.team)]
    r['ncaa_appearance'] = [int(t in ncaa.get(int(s), {}).get('apps', ()) or t in NO_CONTEST.get((config.G, int(s)), {}))
                            for s, t in zip(r.season, r.team)]
    rounds = tournament_rounds(d)
    rounds.update(nit_rounds(d, {s: k['sel'] for s, k in kd.items() if k['sel']}))

    def round_as_of(season, team, ds):
        code = ''
        for gd, c in rounds.get((int(season), team), ()):
            if gd <= ds:
                code = c
        return code
    r['ncaa_round'] = [round_as_of(s, t, ds) for s, t, ds in zip(r.season, r.team, r.date)]

    # attach record + last game as of each rating date (the team's latest game on or before it)
    r = r.sort_values('date')
    g2 = g[['season', 'team', 'date', 'record', 'regular_record', 'playoff_record', 'last_match']].rename(columns={'date': 'last_match_date'}).sort_values('last_match_date')
    r['_d'] = pd.to_datetime(r.date)
    g2['_d'] = pd.to_datetime(g2.last_match_date)
    r = pd.merge_asof(r, g2.drop(columns='season'), on='_d', by='team', direction='backward')
    r.loc[r.last_match_date.notna() & (r.last_match_date < (r.season - 1).astype(str) + '-07-01'),
          ['record', 'regular_record', 'playoff_record', 'last_match', 'last_match_date']] = None
    for c in ('record', 'regular_record', 'playoff_record'):
        r[c] = r[c].fillna('0-0')
    r = r.drop(columns='_d')

    # tournament odds and projected regular-season record (tourney_odds.py), every game day
    odds, mu = tourney_odds.compute(d, teams, r, kd, cur)
    if len(odds):
        r = r.merge(odds.drop(columns='season'), on=['date', 'team'], how='left')
    else:
        r['tourney_odds'] = r['title_odds'] = r['proj'] = r['proj_games'] = None
        for c in tourney_odds.EXT:
            r[c] = None
    # the March Madness race (before Selection Sunday): conference title, a top-4 seed, the Final Four
    r['ff_odds'] = r['adv_5']
    for c in ('conf_odds', 'top4_odds', 'ff_odds'):
        r[c] = r[c].astype(object).where(r[c].notna(), None)
    for c in ('tourney_odds', 'title_odds'):
        r[c + '_rank'] = r.groupby('date')[c].rank(ascending=False, method='min')
        r[c] = r[c].astype(object).where(r[c].notna(), None)
        r[c + '_rank'] = r[c + '_rank'].astype('Int64').astype(object).where(r[c + '_rank'].notna(), None)
    r['proj'] = r.proj.where(r.proj.apply(lambda v: isinstance(v, list)), None)
    r['proj_games'] = r.proj_games.astype('Int64').astype(object).where(r.proj.notna(), None)

    if os.path.exists(f'{OUT}/seasons'):
        shutil.rmtree(f'{OUT}/seasons')
    if os.path.exists(f'{OUT}/teams'):
        shutil.rmtree(f'{OUT}/teams')
    cols = ['rank', 'conf_rank', 'team', 'display_name', 'conference', 'rating', 'rating_o', 'rating_d', 'rank_o', 'rank_d',
            'record', 'regular_record', 'playoff_record', 'last_match', 'last_match_date', 'conference_champ', 'ncaa_status', 'ncaa_appearance', 'ncaa_round',
            'tourney_odds', 'tourney_odds_rank', 'title_odds', 'title_odds_rank', 'proj', 'proj_games',
            'conf_odds', 'top4_odds', 'ff_odds']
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
             'record', 'regular_record', 'playoff_record', 'last_match', 'last_match_date', 'eor', 'final', 'conference_champ', 'ncaa_status', 'ncaa_appearance', 'ncaa_round',
             'tourney_odds', 'tourney_odds_rank', 'title_odds', 'title_odds_rank', 'proj', 'proj_games']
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
        cur_name = names[(int(info.season), slug)]
        hist_names = sorted({n for (y, t), n in names.items() if t == slug and n != cur_name})
        all_confs = list(dict.fromkeys(t1[t1.slug == slug].sort_values('season', ascending=False).conf_abbr))
        dump(f'{OUT}/teams/{slug}.json', {'team': slug, 'display_name': cur_name, 'conference': info.conf_abbr,
                                          'cols': tcols, 'seasons': summary})
        index.append({'name': slug, 'slug': slug, 'display_name': cur_name, 'conference': info.conf_abbr,
                      'all_conferences': all_confs, 'historical_names': hist_names, 'active': int(info.season) == cur})
    index.sort(key=lambda t: t['display_name'])
    dump(f'{OUT}/teams_index.json', index)
    champions_and_goat(r, d, kd, ncaa)

    # Daily Matchups (daily_matchups.py): every D1-vs-D1 game from the ratings going into its day, with win
    # probability, line, O/U and stakes; one file per season, {cols, rows}
    # tip-off times and ESPN notes: data/espn_meta.csv.gz (backfill, 12/2026), then the games themselves
    # (fetch.py saves both since then)
    dg = tourney_odds.with_schedule(d)
    # March Madness tab: every tournament from Selection Sunday on (march_madness.py)
    march_madness.build(dg, odds, r, kd, cur, lambda slug, y: names.get((y, slug), slug))
    meta = {}
    if os.path.exists('data/espn_meta.csv.gz'):
        m = pd.read_csv('data/espn_meta.csv.gz')
        meta = {int(e): (st if st == st else None, nt if nt == nt else None) for e, st, nt in zip(m.espn_id, m.start, m.note)}
    if 'start' in dg:
        x = dg[dg.espn_id.notna() & dg.start.notna()]
        meta.update({int(e): (st, nt if nt == nt else None) for e, st, nt in zip(x.espn_id, x.start, x.get('note', pd.Series(None, index=x.index)))})
    dm = daily_matchups.build(dg, r, mu, kd, json.load(open(tourney_odds.MODEL)), confs, meta, cur)
    daily_matchups.add_juice(dm, {y for y in dm if y != cur})
    schools = dict(zip(zip(t1.season, t1.slug), t1.school))
    if os.path.exists(f'{OUT}/daily_matchups'):
        shutil.rmtree(f'{OUT}/daily_matchups')
    for y, days in dm.items():
        dump(f'{OUT}/daily_matchups/{y}.json', daily_matchups.season_table(y, days, names, schools, kd[y]['labels']))
    live = cur if any(g['result'] is None for dd in dm.get(cur, []) for g in dd['games']) else None
    dump(f'{OUT}/daily_matchups/index.json', {'seasons': sorted(dm, reverse=True), 'live_season': live})

    # Rivalries (rivalries.py): every D1 pair that has met, ranked by the fleet ruleset, with the Daily
    # Matchups numbers on each meeting; school names (the era's)
    latest_school = t1.sort_values('season').groupby('slug').school.last().to_dict()
    rivalries.build(dg, dm, set(zip(t1.season, t1.slug)), lambda slug, y: schools.get((y, slug), latest_school.get(slug, slug)), cur)
    print(f'{config.MODEL}: {len(seasons)} seasons, {sum(len(k["snaps"]) for k in kd.values())} snapshots, {len(index)} teams')


if __name__ == '__main__':
    main()
