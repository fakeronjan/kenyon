"""Current-season games and teams from ESPN's public scoreboard and standings.

  data/games_current.csv   every final game of the current season involving a D1 team
  data/teams_current.csv   this season's D1 teams: slug, conference, display name, ESPN id
  data/schedule_current.csv the games still to play, through the national championship (tournament odds)
  (games and schedule both carry ESPN's tip-off time and game note, for Daily Matchups; past seasons' are in
   data/espn_meta.csv.gz)
  data/bracket_current.json the NCAA tournament bracket from Selection Sunday on (tournament odds)
  data/ncaa_seeds.json, data/ncaa_regions.json  every tournament's seeds and regions, this season's added from the bracket

Teams use Sports Reference slugs (the identity of every past season). An ESPN id seen in an
earlier season keeps that season's slug; a school new to D1 gets a slug from its name, and the
run prints it so it can be checked. Earlier days are kept from the last run; the last few days
are fetched again each run so late finals and score fixes land."""
import datetime as dt
import json
import os
import re
import sys
import time
import unicodedata

import pandas as pd
import requests

from config import ESPN
from engine import NON_D1

API = 'https://site.api.espn.com/apis'
REFETCH_DAYS = 4
# ESPN conference abbreviation -> Sports Reference's, so every season reads the same
CONF = {'aeast': 'AmEast', 'American': 'American', 'atl10': 'A-10', 'acc': 'ACC', 'ASUN': 'A-Sun', 'big12': 'Big 12',
        'bige': 'Big East', 'bsky': 'Big Sky', 'bsou': 'Big South', 'big10': 'Big Ten', 'bigw': 'Big West', 'col': 'CAA',
        'usa': 'CUSA', 'hor': 'Horizon', 'ivy': 'Ivy', 'Metro': 'MAAC', 'midam': 'MAC', 'meac': 'MEAC', 'mvc': 'MVC',
        'mwest': 'MWC', 'neast': 'NEC', 'ovc': 'OVC', 'pac12': 'Pac-12', 'pat': 'Patriot', 'sec': 'SEC', 'south': 'Southern',
        'land': 'Southland', 'swac': 'SWAC', 'summ': 'Summit', 'belt': 'Sun Belt', 'UAC': 'UAC', 'wcc': 'WCC', 'wac': 'WAC'}


def get(url, **params):
    for i in range(4):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(5 * (i + 1))
    sys.exit(f'ESPN request failed: {url} {params}')


def slugify(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    s = s.replace('&', ' ').replace("'", '').replace('.', '')
    return re.sub(r'[^a-z0-9]+', '-', s).strip('-')


def current_season(today):
    return today.year + 1 if today.month >= 7 else today.year


def teams(season, hist):
    """D1 teams this season from ESPN's standings (every conference's members)."""
    known = (hist.dropna(subset=['espn_id']).sort_values('season')
             .assign(espn_id=lambda x: x.espn_id.astype(int)).groupby('espn_id').slug.last().to_dict())
    conf_names = hist.drop_duplicates('conf_abbr', keep='last').set_index('conf_abbr').conf_name.to_dict()
    d = get(f'{API}/v2/sports/basketball/{ESPN}/standings', group=50, season=season)
    rows = []
    for c in d.get('children', []):
        abbr = CONF.get(c.get('abbreviation'))
        if abbr is None:
            print('NEW CONFERENCE (add to CONF):', c.get('abbreviation'), c.get('name'))
            abbr = c.get('shortName') or c.get('name')
        for e in c['standings']['entries']:
            t = e['team']
            tid = int(t['id'])
            slug = known.get(tid)
            if slug is None:
                slug = slugify(t['location'])
                print('NEW D1 SCHOOL (check slug):', tid, t['displayName'], '->', slug)
            rows.append(dict(season=season, slug=slug, school=t['location'], conf=slugify(abbr), conf_abbr=abbr,
                             display_name=t['displayName'], espn_id=tid, d1=True,
                             conf_name=conf_names.get(abbr, c.get('name'))))
    out = pd.DataFrame(rows)
    dup = out[out.slug.duplicated(keep=False)]
    if len(dup):
        sys.exit(f'two ESPN teams share a slug: {dup[["espn_id", "display_name", "slug"]].values.tolist()}')
    return out


def game_type(e, c):
    """REG, NCAA, NIT, POST (other postseason) or CTOURN (conference tournament: ESPN's note names a
    "Tournament" or a "Championship" round of a conference game)."""
    note = ' '.join(n.get('headline', '') for n in c.get('notes', []))
    if 'NCAA' in note and ('Championship' in note or 'Tournament' in note or 'First Four' in note):
        return 'NCAA'
    if 'NIT' in note:
        return 'NIT'
    if e['season']['type'] == 3:
        return 'POST'
    if ('Tournament' in note or 'Championship' in note) and c.get('conferenceCompetition'):
        return 'CTOURN'
    return 'REG'


def start_note(e, c):
    """Tip-off (UTC ISO, when ESPN marks the time valid) and the competition's note headlines (Daily Matchups)."""
    start = e.get('date') if c.get('timeValid', True) else None
    return start, ' | '.join(n.get('headline', '') for n in c.get('notes', []) if n.get('headline'))


def day_schedule(day, season, ids):
    """Games not yet played on one day (both schools known): the tournament-odds sim's schedule."""
    d = get(f'{API}/site/v2/sports/basketball/{ESPN}/scoreboard', dates=day.strftime('%Y%m%d'), groups=50, limit=500)
    rows = []
    for e in d.get('events', []):
        c = e['competitions'][0]
        if c['status']['type'].get('completed') or e['season']['year'] != season or c['status']['type'].get('name') in ('STATUS_CANCELED', 'STATUS_POSTPONED'):
            continue
        side = {t['homeAway']: t for t in c['competitors']}
        h, a = side.get('home'), side.get('away')
        if not h or not a:
            continue
        hid, aid = int(h['team'].get('id') or 0), int(a['team'].get('id') or 0)
        if hid not in ids and aid not in ids:
            continue
        start, note = start_note(e, c)
        rows.append(dict(season=season, date=day.isoformat(), home=ids.get(hid, NON_D1), away=ids.get(aid, NON_D1),
                         neutral=bool(c.get('neutralSite')), type=game_type(e, c), espn_id=int(e['id']), start=start, note=note))
    return rows


def day_games(day, season, ids):
    d = get(f'{API}/site/v2/sports/basketball/{ESPN}/scoreboard', dates=day.strftime('%Y%m%d'), groups=50, limit=500)
    rows = []
    for e in d.get('events', []):
        c = e['competitions'][0]
        if not c['status']['type'].get('completed') or e['season']['year'] != season:
            continue
        side = {t['homeAway']: t for t in c['competitors']}
        h, a = side.get('home'), side.get('away')
        if not h or not a or h.get('score') in (None, '') or a.get('score') in (None, ''):
            continue
        hs, as_ = int(float(h['score'])), int(float(a['score']))
        if hs == as_:   # forfeits and cancelled games come through as 0-0
            continue
        hid, aid = int(h['team']['id']), int(a['team']['id'])
        if hid not in ids and aid not in ids:
            continue
        typ = game_type(e, c)
        per = c['status'].get('period') or 2
        rows.append(dict(season=season, date=day.isoformat(),
                         home=ids.get(hid), away=ids.get(aid),
                         home_name=h['team'].get('displayName') or h['team'].get('location'),
                         away_name=a['team'].get('displayName') or a['team'].get('location'),
                         neutral=bool(c.get('neutralSite')), home_pts=hs, away_pts=as_,
                         ot=(f'{per - 2}OT' if per > 3 else 'OT') if per > 2 else '',
                         type=typ, source='espn', espn_id=int(e['id']), start=start_note(e, c)[0], note=start_note(e, c)[1]))
    return rows


def bracket(season, ids):
    """The NCAA tournament bracket from ESPN's bracket page, once it's posted (Selection Sunday): every game
    by round (0 First Four, 1 first round ... 6 final) and position (game p of a round feeds game ceil(p/2)
    of the next; first-round games 1-8 are region 1 and so on, regions 1 and 2 meet in the Final Four),
    each side's school and seed (None until known). tourney_odds.py builds the rest of the bracket from it.
    None if the page has no bracket yet."""
    url = f'https://www.espn.com/{ESPN}/bracket/_/season/{season}'
    try:
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30)
        html = r.text if r.status_code == 200 else ''
        j = html.find('"matchups":')
        if j < 0:
            return None
        games, _ = json.JSONDecoder().raw_decode(html[j + len('"matchups":'):])
        j = html.find('"regions":[')
        regions, _ = json.JSONDecoder().raw_decode(html[j + len('"regions":'):]) if j >= 0 else ([], 0)
    except (requests.RequestException, ValueError):
        print('bracket page unavailable:', url)
        return None
    out = []
    for m in games:
        sides = []
        for k in ('competitorOne', 'competitorTwo'):
            c = m.get(k) or {}
            tid = int(c['id']) if str(c.get('id', '')).isdigit() else None
            seed = int(c['seed']) if str(c.get('seed', '')).isdigit() else None
            sides.append({'team': ids.get(tid) if tid else None, 'seed': seed})
        out.append({'round': m.get('roundId'), 'pos': m.get('bracketLocation'), 'region': m.get('regionId'),
                    'espn_id': int(m['id']) if str(m.get('id', '')).isdigit() else None, 'a': sides[0], 'b': sides[1]})
    if sum(1 for g in out if g['round'] == 1) != 32:
        return None
    return {'season': season, 'games': out,
            'regions': {int(r['id']): region_label(r.get('labelPrimary')) for r in regions if str(r.get('id', '')).isdigit()}}


def region_label(raw):
    """ESPN's region label, shortened: 'MIDWEST' -> 'Midwest'; the women's host-city regionals
    ('REGIONAL 1 IN ALBANY', 'Regional 2 - Birmingham') -> 'Albany 1'."""
    s = ' '.join((raw or '').split()).title()
    m = re.match(r'^Regional (\d+)(?: In| -)? (.+)$', s)
    return f'{m[2]} {m[1]}' if m else s


def save_seeds(b):
    """Add the bracket's seeds and regions to data/ncaa_seeds.json and data/ncaa_regions.json ({season: {team:
    seed or region}}): tourney_odds.py and the March Madness tab read every tournament's from there."""
    seeds, regions = {}, {}
    for g in b['games']:
        for sd in (g['a'], g['b']):
            if sd['team'] and sd['seed']:
                seeds[sd['team']] = sd['seed']
        if g['round'] == 1 and g['pos']:
            for sd in (g['a'], g['b']):
                if sd['team']:
                    regions[sd['team']] = b['regions'].get((g['pos'] - 1) // 8 + 1, '')
    for g in b['games']:   # First Four teams: the game's region, else the region of the slot its winner fills
        if g['round'] == 0:
            for sd, o in ((g['a'], g['b']), (g['b'], g['a'])):
                if sd['team'] and sd['team'] not in regions:
                    regions[sd['team']] = b['regions'].get(g['region'], '') if g['region'] else regions.get(o['team'], '')
    for path, new in (('data/ncaa_seeds.json', seeds), ('data/ncaa_regions.json', regions)):
        cur = json.load(open(path)) if os.path.exists(path) else {}
        cur[str(b['season'])] = dict(sorted(new.items()))
        with open(path, 'w') as f:
            json.dump(dict(sorted(cur.items())), f, indent=0)


def main():
    today = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date()   # US Eastern (standard time)
    season = current_season(today)
    hist = pd.read_csv('data/teams_hist.csv')
    t = teams(season, hist)
    t.to_csv('data/teams_current.csv', index=False)
    ids = dict(zip(t.espn_id, t.slug))
    path = 'data/games_current.csv'
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(old) and (old.season != season).any():
        old = pd.DataFrame()   # a new season: start over
    start = dt.date(season - 1, 11, 1)
    if len(old):
        start = max(start, dt.date.fromisoformat(old.date.max()) - dt.timedelta(days=REFETCH_DAYS))
        old = old[old.date < start.isoformat()]
    rows, day = [], start
    while day <= today:
        rows += day_games(day, season, ids)
        day += dt.timedelta(days=1)
    new = pd.DataFrame(rows)
    g = pd.concat([old, new], ignore_index=True)
    if len(g):
        g = g.drop_duplicates('espn_id', keep='last').sort_values(['date', 'espn_id'])
    g.to_csv(path, index=False)
    # the rest of the season's schedule, through the national championship (tourney_odds.py)
    rows, day = [], today
    while day <= dt.date(season, 4, 10):
        rows += day_schedule(day, season, ids)
        day += dt.timedelta(days=1)
    sched = pd.DataFrame(rows, columns=['season', 'date', 'home', 'away', 'neutral', 'type', 'espn_id', 'start', 'note'])
    if len(g):
        sched = sched[~sched.espn_id.isin(g.espn_id)]
    sched.to_csv('data/schedule_current.csv', index=False)
    # the NCAA tournament bracket, once it's out (March on)
    if today.month in (3, 4):
        b = bracket(season, ids)
        if b is not None:
            with open('data/bracket_current.json', 'w') as f:
                json.dump(b, f, separators=(',', ':'))
            save_seeds(b)
    print(f'season {season}: {len(t)} D1 teams, {len(g)} games through {g.date.max() if len(g) else "-"}'
          f' ({len(new)} fetched from {start}), {len(sched)} still to play')


if __name__ == '__main__':
    main()
