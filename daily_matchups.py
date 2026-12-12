"""Daily Matchups (identical in KENYON and HOLDSCLAW): every Division I game of a day, previewed from the
ratings going into it - win probability, the line and O/U (projected total), and the stakes (each team's
tournament and title odds with a win vs with a loss). After the games: the final score and whether the
pick was right. The college port of DUNCAN's daily_matchups.py.

Win probability and stakes come from the tournament-odds run going into the day (tourney_odds.py, which
captures them from the same 10,000 simulations): regular-season games by the value of one more win
(DUNCAN's regression), conference-tournament and NCAA tournament games by splitting the simulations on the
game's result (NCAA games: title odds only, the field is set). Games with no run before them (a season's
opening day) and other postseason games (NIT and the rest) get the win probability from the ratings alone
and no stakes. Games against schools outside Division I are left out.

Line and O/U (fit on every D1-vs-D1 game, research: power-rankings-research/ncaa-matchups-2026-12):
    margin = LINE_LAM * (home rating - away rating + home edge)   (the sim's home edge; 0 on neutral courts)
    total  = 2 * mu + TOTAL_B * (both offenses - both defenses)
        mu = points per team-game this season so far, shrunk toward last season's (MU_PRIOR_GAMES)
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.special import ndtr

import config

LINE_LAM = {'men': 1.075, 'women': 1.106}[config.G]   # leave-one-season-out MAE 8.8 (men) / 9.6 (women) vs 12.0 / 14.5 pick'em
TOTAL_B = {'men': 0.939, 'women': 0.933}[config.G]    # O/U MAE 14.0 / 13.1 vs 16.1 / 15.1 league average only
MU_PRIOR_GAMES = 400
TITLE_K_START, TITLE_K_END = 4.0, 8.0                 # Juice: title swing weight, ramping over the regular season

# Conference tournament names ("Big Ten Tournament")
CT_NAME = {'ACC': 'ACC', 'SEC': 'SEC', 'MAC': 'MAC', 'MEAC': 'MEAC', 'SWAC': 'SWAC', 'MAAC': 'MAAC', 'CAA': 'CAA', 'WCC': 'WCC',
           'WAC': 'WAC', 'NEC': 'NEC', 'MVC': 'Missouri Valley', 'MWC': 'Mountain West', 'OVC': 'Ohio Valley', 'AAC': 'American',
           'American': 'American', 'CUSA': 'Conference USA', 'A-10': 'Atlantic 10', 'A-Sun': 'ASUN', 'AmEast': 'America East',
           'Mid-Cont': 'Mid-Continent', 'MW Coll': 'Midwestern Collegiate', 'MW City': 'Midwestern City', 'Big 8': 'Big Eight',
           'GWC': 'Great West', 'GMWC': 'Great Midwest', 'NAC': 'North Atlantic', 'ASC': 'American South', 'AWC': 'American West',
           'ECACN': 'ECAC North', 'ECACM': 'ECAC Metro', 'ECACS': 'ECAC South', 'WCAC': 'WCAC', 'PCAA': 'PCAA', 'GSC': 'Gulf Star',
           'Metro': 'Metro', 'TAAC': 'TAAC', 'ECC': 'East Coast', 'SWC': 'Southwest', 'UAC': 'UAC', 'Southern': 'SoCon',
           'Patriot': 'Patriot League', 'Horizon': 'Horizon League', 'Summit': 'Summit League', 'Ivy': 'Ivy League'}
NCAA_ROUND = {0: 'First Four', 1: 'First Round', 2: 'Second Round', 3: 'Sweet 16', 4: 'Elite Eight', 5: 'Final Four',
              6: 'National Championship'}
NIT_NAME = 'WNIT' if config.G == 'women' else 'NIT'


def _record(w, l):
    return f'{w}-{l}'


def _ct_round(alive, size):
    """Round name from the teams still in a conference tournament before the game."""
    if alive <= 2:
        return 'Final'
    if alive <= 4:
        return 'Semifinals'
    if alive <= 8:
        return 'Quarterfinals'
    return 'Second Round' if alive <= 16 and alive < size else 'First Round'


def _ncaa_rounds(x):
    """{game index: round number} for one season's NCAA games: 0 = First Four / opening round (before the
    main bracket's first day, the first with 8+ games), then 1-6 by each team's main-bracket games."""
    out = {}
    if not len(x):
        return out
    x = x.sort_values('date', kind='stable')
    main = x.groupby('date').size().pipe(lambda c: c[c >= 8].index.min())
    n = {}
    for i, g in zip(x.index, x.itertuples()):
        if g.date < main:
            out[i] = 0
            continue
        k = max(n.get(g.home, 0), n.get(g.away, 0)) + 1
        out[i] = min(k, 6)
        n[g.home] = n[g.away] = k
    return out


def _region(note):
    """The region named in an ESPN note ("... - MIDWEST REGION - 1st Round", "OAKLAND REGIONAL AT SAN DIEGO")."""
    if not isinstance(note, str):
        return None
    for part in note.replace(' | ', ' - ').split(' - '):
        m = re.match(r"^\s*(.*?)\s+REGION(?:AL)?\b", part, re.I)
        if m and m.group(1) and "CHAMPIONSHIP" not in m.group(1).upper():
            return m.group(1).strip().title()
    return None


def _nit_label(x, sel):
    """{game index: 'NIT · Round'} for the NIT bracket after Selection Sunday (rounds from the final back,
    as nit_rounds() in generate_data.py; earlier rounds count up from the first)."""
    out = {}
    g = x[(x.type == 'NIT') & (x.date > sel)].sort_values('date', kind='stable')
    if len(g) < 4:
        return out
    win = {i: (h if hp > ap else a) for i, h, a, hp, ap in zip(g.index, g.home, g.away, g.home_pts, g.away_pts) if hp == hp}
    games_of = {}
    for i, h, a in zip(g.index, g.home, g.away):
        games_of.setdefault(h, []).append(i); games_of.setdefault(a, []).append(i)
    depth = {}
    last = g.index[-1]
    if last in win:
        depth[last] = 0

    def dep(i):
        if i in depth:
            return depth[i]
        depth[i] = None
        if i in win:
            nxt = [j for j in games_of[win[i]] if g.at[j, 'date'] > g.at[i, 'date']]
            if nxt and dep(nxt[0]) is not None:
                depth[i] = dep(nxt[0]) + 1
        return depth[i]
    for i in g.index:
        dep(i)
    vals = [v for v in depth.values() if v is not None]
    top = max(vals) if vals else 0
    for i in g.index:
        k = depth.get(i)
        if k is None:
            out[i] = NIT_NAME
            continue
        name = {0: 'Championship', 1: 'Semifinals', 2: 'Quarterfinals'}.get(k, f'Round {top - k + 1}' if top - k + 1 > 2 else
                                                                            ('First Round' if top - k + 1 == 1 else 'Second Round'))
        out[i] = f'{NIT_NAME} · {name}'
    return out


def build(d, r, mu, kd, model, conf_name, meta, cur):
    """d: games (load_games plus the schedule still to play; type, neutral, ct flag from tourney_odds'
    season_inputs is recomputed here from the labels); r: ratings with rank; mu: tourney_odds matchup rows;
    kd: key_dates(); conf_name: {(season, slug): conf_abbr};
    meta: {espn_id: (start, note)}. Returns {season: [day dicts]}."""
    import tourney_odds
    r = r.copy(); r['date'] = pd.to_datetime(r.date)
    snaps = {dd: x.set_index('team') for dd, x in r.groupby('date')}
    sdates = np.array(sorted(snaps))
    hca_season = r.sort_values('date').groupby('season').hca.last().to_dict()
    mu = mu.copy(); mu['date'] = pd.to_datetime(mu.date)
    cap = {(dd, h, a): row for dd, h, a, row in zip(mu.date, mu.home, mu.away, mu.itertuples(index=False))}
    ks = sorted(model['curve'], key=float)
    sd0 = float(model['curve'][ks[0]])
    out = {}
    played_all = d[d.home_pts.notna()]
    tp = pd.concat([played_all[['season', 'home_pts']].rename(columns={'home_pts': 'p'}),
                    played_all[['season', 'away_pts']].rename(columns={'away_pts': 'p'})])
    season_mu = tp.groupby('season').p.mean().to_dict()
    prev_ct = None
    for y in sorted(kd):
        sel = kd[y]['sel'] or tourney_odds.SELECTION_SUNDAY.get(y)
        if not sel:
            continue
        sel = pd.Timestamp(sel)
        gy = d[d.season == y].copy()
        A = model['A'][str(max(int(e) for e in model['A'] if int(e) <= y))]
        hca = float(hca_season.get(y, 0.0))
        prev_mu = float(season_mu.get(y - 1, season_mu.get(y, 70.0)))
        # records going into each day (every game, including those against non-D1 schools)
        rec, day_rec = {}, {}
        for dd, x in gy[gy.home_pts.notna()].sort_values('date').groupby('date'):
            day_rec[dd] = dict(rec)
            for h, a, hp, ap in zip(x.home, x.away, x.home_pts, x.away_pts):
                for t, won in ((h, hp > ap), (a, ap > hp)):
                    w, l = rec.get(t, (0, 0)); rec[t] = (w + won, l + (not won))
        # conference tournaments: which games, and how many teams were left before each
        tconf = {s: c for (yy, s), c in conf_name.items() if yy == y}
        pre = gy[~gy.type.isin(['NCAA', 'NIT', 'POST']) & (gy.date <= sel)]
        det = set().union(*tourney_odds.ct_detect(pre[pre.home_pts.notna()], tconf, sel).values()) if len(pre) else set()
        is_ct = gy.index.isin(det) | (gy.type.eq('CTOURN') & (gy.date >= sel - pd.Timedelta(days=21)))
        ctg = gy[is_ct & (gy.home.map(tconf) == gy.away.map(tconf))]
        size = {c: len(set(x.home) | set(x.away)) for c, x in ctg.groupby(ctg.home.map(tconf))}
        if prev_ct and not len(gy[gy.type == 'NCAA']):   # season in progress: tournaments may not be complete
            size = {c: max(v, prev_ct.get(c, 0)) for c, v in size.items()}
        ct_label = {}
        for c, x in ctg.sort_values('date', kind='stable').groupby(ctg.home.map(tconf)):
            gone = 0
            for dd, z in x.groupby('date'):
                for i in z.index:
                    ct_label[i] = f'{CT_NAME.get(c, c)} Tournament · {_ct_round(size[c] - gone, size[c])}'
                gone += int(z.home_pts.notna().sum())
        prev_ct = {c: v for c, v in size.items()}
        ncaa = gy[gy.type == 'NCAA']
        nr = _ncaa_rounds(ncaa)
        nit = _nit_label(gy, sel)
        # mu (league scoring) going into each day
        mu_day, s_, n_ = {}, 0.0, 0
        for dd in sorted(gy.date.unique()):
            mu_day[dd] = (s_ + MU_PRIOR_GAMES * prev_mu) / (n_ + MU_PRIOR_GAMES)
            z = gy[(gy.date == dd) & gy.home_pts.notna()]
            s_ += float(z.home_pts.sum() + z.away_pts.sum()); n_ += 2 * len(z)
        d1 = gy[gy.home.isin(tconf) & gy.away.isin(tconf)]
        unplayed = d1[d1.home_pts.isna()]
        preview = unplayed.date.min() if len(unplayed) else None
        first_reg = gy.date.min(); last_reg = pre.date.max() if len(pre) else sel
        days = []
        for dd, x in d1.groupby('date'):
            if preview is not None and dd > preview:
                break                                   # live season: preview the next game day only
            k = np.searchsorted(sdates, np.datetime64(dd), side='left') - 1
            if k < 0:
                continue
            rt = snaps[pd.Timestamp(sdates[k])]
            games = []
            for i, g in zip(x.index, x.itertuples()):
                h, a = g.home, g.away
                if h not in rt.index or a not in rt.index:
                    continue
                rh, ra = rt.loc[h], rt.loc[a]
                hp = 0.0 if g.neutral else hca
                c = cap.get((dd, h, a))
                stakes = None
                if c is not None:
                    p_home = float(c.p_home)
                    stakes = {'home': {'po_win': c.h_fw, 'po_loss': c.h_fl, 'title_win': c.h_tw, 'title_loss': c.h_tl},
                              'away': {'po_win': c.a_fw, 'po_loss': c.a_fl, 'title_win': c.a_tw, 'title_loss': c.a_tl}}
                    stakes = {s: {kk: (None if vv is None or vv != vv else float(vv)) for kk, vv in v.items()} for s, v in stakes.items()}
                    # tournament odds are blank for a team in the field in every simulation: when only one
                    # side is (a conference-tournament game), that side is in either way
                    for s1, s2 in (('home', 'away'), ('away', 'home')):
                        if stakes[s1]['po_win'] is None and stakes[s2]['po_win'] is not None:
                            stakes[s1]['po_win'] = stakes[s1]['po_loss'] = 1.0
                else:
                    # no run before it (opening day) or not in the sim (NIT, other postseason): ratings alone,
                    # with the regular season's rating uncertainty where it applies
                    sd = sd0 if dd <= last_reg and g.type not in ('NCAA', 'NIT', 'POST') else 0.0
                    p_home = float(ndtr(A * (rh.rating - ra.rating + hp) / np.sqrt(1 + 2 * (A * sd) ** 2)))
                margin = LINE_LAM * (rh.rating - ra.rating + hp)
                total = 2 * mu_day[dd] + TOTAL_B * ((rh.rating_o + ra.rating_o) - (rh.rating_d + ra.rating_d))
                rc = day_rec.get(dd, rec)
                st, note = meta.get(int(g.espn_id), (None, None)) if g.espn_id == g.espn_id else (None, None)
                post = None
                if i in ct_label:
                    post = ct_label[i]
                elif g.type == 'NCAA':
                    rg = _region(note)
                    post = 'NCAA Tournament · ' + NCAA_ROUND[nr.get(i, 1)] + (f' · {rg}' if rg and nr.get(i, 1) in (1, 2, 3, 4) else '')
                elif i in nit:
                    post = nit[i]
                game = {
                    'home': h, 'away': a, 'neutral': bool(g.neutral),
                    'hconf': tconf.get(h), 'aconf': tconf.get(a),
                    'home_record': _record(*rc.get(h, (0, 0))), 'away_record': _record(*rc.get(a, (0, 0))),
                    'home_rank': int(rh['rank']), 'away_rank': int(ra['rank']),
                    'p_home': round(p_home, 4),
                    'line': round(float(margin) * 2) / 2,
                    'total': round(float(total) * 2) / 2,
                    'stakes': None if stakes is None else
                              {s: {kk: (None if vv is None else round(vv, 4)) for kk, vv in v.items()} for s, v in stakes.items()},
                    'kickoff': st if isinstance(st, str) and st else None,
                    'result': None,
                }
                if post:
                    game['post'] = post
                if g.home_pts == g.home_pts:
                    game['result'] = {'home': int(g.home_pts), 'away': int(g.away_pts)}
                game['_q'] = (min(rh.rating, ra.rating), max(rh.rating, ra.rating))
                game['_post'] = g.type in ('NCAA', 'NIT', 'POST') or i in ct_label
                games.append(game)
            if games:
                days.append({'date': str(pd.Timestamp(dd).date()), 'playoffs': any(gg['_post'] and 'post' in gg and gg['post'].startswith('NCAA') for gg in games),
                             'games': games})
        out[y] = days
    return out


def _pct(ref_sorted, x):
    lo = np.searchsorted(ref_sorted, x, side='left')
    hi = np.searchsorted(ref_sorted, x, side='right')
    return ((lo + hi + 1) / 2) / len(ref_sorted)


def add_juice(seasons, pool_seasons):
    """As DUNCAN: Quality = 35% the worse team's rating, 35% the better team's, 30% closeness; Stakes = both
    teams' tournament-odds swing + K x their title-odds swing (K 4 -> 8 over the regular season, 8 in the
    postseason). Each ranked 0-100 against completed seasons; Juice = sqrt(Quality x Stakes)."""
    rows = []
    for season, days in seasons.items():
        rs_days = [d['date'] for d in days if not any(g['_post'] for g in d['games'])]
        first, last = (rs_days[0], rs_days[-1]) if rs_days else (None, None)
        span = (pd.Timestamp(last) - pd.Timestamp(first)).days if rs_days else 1
        for d in days:
            for g in d['games']:
                if g['_post'] or not rs_days:
                    k = TITLE_K_END
                else:
                    frac = (pd.Timestamp(d['date']) - pd.Timestamp(first)).days / max(span, 1)
                    k = TITLE_K_START + (TITLE_K_END - TITLE_K_START) * min(frac, 1.0)
                qmin, qmax = g.pop('_q')
                g.pop('_post')
                close = 1 - abs(2 * g['p_home'] - 1)
                stake = None
                if g['stakes'] is not None:
                    st = list(g['stakes'].values())
                    po = sum((s['po_win'] or 0) - (s['po_loss'] or 0) for s in st)
                    ti = sum((s['title_win'] or 0) - (s['title_loss'] or 0) for s in st)
                    stake = po + k * ti
                rows.append((g, season in pool_seasons, qmin, qmax, close, stake))
    if not rows:
        return
    df = pd.DataFrame([r[1:] for r in rows], columns=['pool', 'qmin', 'qmax', 'close', 'stake'])
    ref = df[df['pool']]
    parts = {c: np.sort(ref[c].to_numpy()) for c in ('qmin', 'qmax', 'close')}
    q_raw = sum(w * _pct(parts[c], df[c].to_numpy()) for c, w in (('qmin', .35), ('qmax', .35), ('close', .3)))
    q = _pct(np.sort(q_raw[df['pool'].to_numpy()]), q_raw) * 100
    st_ref = np.sort(ref['stake'].dropna().to_numpy())
    for (g, *_), qq, ss in zip(rows, q, df['stake']):
        g['quality'] = int(round(min(qq, 100)))
        if pd.isna(ss):
            g['stakes_score'] = g['juice'] = None
        else:
            s_pct = min(_pct(st_ref, ss) * 100, 100)
            g['stakes_score'] = int(round(s_pct))
            g['juice'] = int(round(np.sqrt(min(qq, 100) * s_pct)))


COLS = ['date', 'home', 'away', 'hconf', 'aconf', 'neutral', 'home_record', 'away_record',
        'home_rank', 'away_rank', 'p_home', 'line', 'total', 'kickoff', 'post', 'h_fw', 'h_fl', 'h_tw', 'h_tl',
        'a_fw', 'a_fl', 'a_tw', 'a_tl', 'quality', 'stakes_score', 'juice', 'home_pts', 'away_pts']


def season_table(y, days, display, school, labels):
    """One season's file: games as {cols, rows} (the page's usual table form), plus each team's name that
    season and short school name (picks, lines and results), and the Standings' labels for its key days."""
    rows = []
    teams = {t for d in days for g in d['games'] for t in (g['home'], g['away'])}
    for d in days:
        for g in d['games']:
            s = g['stakes'] or {}
            hs, as_ = s.get('home') or {}, s.get('away') or {}
            res = g['result'] or {}
            rows.append([d['date'], g['home'], g['away'], g['hconf'], g['aconf'],
                         int(g['neutral']), g['home_record'], g['away_record'], g['home_rank'], g['away_rank'], g['p_home'],
                         g['line'], g['total'], g['kickoff'], g.get('post'), hs.get('po_win'), hs.get('po_loss'),
                         hs.get('title_win'), hs.get('title_loss'), as_.get('po_win'), as_.get('po_loss'),
                         as_.get('title_win'), as_.get('title_loss'), g['quality'], g['stakes_score'], g['juice'],
                         res.get('home'), res.get('away')])
    return {'season': int(y), 'cols': COLS, 'rows': rows,
            'names': {t: display.get((y, t), t) for t in sorted(teams)},
            'schools': {t: school.get((y, t), display.get((y, t), t)) for t in sorted(teams)},
            'labels': labels}
