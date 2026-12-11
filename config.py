"""The only file that differs between the KENYON (men) and HOLDSCLAW (women) repos."""
MODEL = 'KENYON'
G = 'men'
ESPN = 'mens-college-basketball'
PAGE = 'ncaam'
# Rolling window of 110 game days (2026-12, the fleet design: between the NBA's and WNBA's share of a
# season, a little longer for one-and-done playoffs; last season rolls off by the end of the regular season).
# RIDGE_LAM: mock games per team pulling it toward its conference average, 20% of a median team's full
# regular season of evidence in this window (E_full = 14.02 weighted games); see engine.py.
WINDOW, CAP, RIDGE_LAM = 110, 35.0, 2.804
# Short-season tags (copy pending Ronjan's approval)
DISRUPTED = {
    '2020': {'tag': 'COVID', 'category': 'covid',
             'note': 'The 2019-20 season ended on March 12, 2020, when the NCAA tournament was cancelled'},
    '2021': {'tag': 'COVID', 'category': 'covid',
             'note': 'The 2020-21 season started late (November 25) with shorter schedules, and the whole NCAA tournament was played in Indiana'},
}
D1_ONLY_RECORDS_THROUGH = 1992   # men 1985-92: Sports Reference lists only D1 opponents

# NCAA finals before the data window (season, champion, runner-up), so 👑 / 🥈 counts are all-time
# like DUNCAN's (cumulative through each season). On-court results, vacated or not.
PRE_FINALS = [
    (1939, 'oregon', 'ohio-state'), (1940, 'indiana', 'kansas'), (1941, 'wisconsin', 'washington-state'),
    (1942, 'stanford', 'dartmouth'), (1943, 'wyoming', 'georgetown'), (1944, 'utah', 'dartmouth'),
    (1945, 'oklahoma-state', 'new-york-university'), (1946, 'oklahoma-state', 'north-carolina'),
    (1947, 'holy-cross', 'oklahoma'), (1948, 'kentucky', 'baylor'), (1949, 'kentucky', 'oklahoma-state'),
    (1950, 'city-college-of-new-york', 'bradley'), (1951, 'kentucky', 'kansas-state'), (1952, 'kansas', 'st-johns-ny'),
    (1953, 'indiana', 'kansas'), (1954, 'la-salle', 'bradley'), (1955, 'san-francisco', 'la-salle'),
    (1956, 'san-francisco', 'iowa'), (1957, 'north-carolina', 'kansas'), (1958, 'kentucky', 'seattle'),
    (1959, 'california', 'west-virginia'), (1960, 'ohio-state', 'california'), (1961, 'cincinnati', 'ohio-state'),
    (1962, 'cincinnati', 'ohio-state'), (1963, 'loyola-il', 'cincinnati'), (1964, 'ucla', 'duke'),
    (1965, 'ucla', 'michigan'), (1966, 'texas-el-paso', 'kentucky'), (1967, 'ucla', 'dayton'),
    (1968, 'ucla', 'north-carolina'), (1969, 'ucla', 'purdue'), (1970, 'ucla', 'jacksonville'),
    (1971, 'ucla', 'villanova'), (1972, 'ucla', 'florida-state'), (1973, 'ucla', 'memphis'),
    (1974, 'north-carolina-state', 'marquette'), (1975, 'ucla', 'kentucky'), (1976, 'indiana', 'michigan'),
    (1977, 'marquette', 'north-carolina'), (1978, 'kentucky', 'duke'), (1979, 'michigan-state', 'indiana-state'),
    (1980, 'louisville', 'ucla'), (1981, 'indiana', 'north-carolina'), (1982, 'north-carolina', 'georgetown'),
    (1983, 'north-carolina-state', 'houston'), (1984, 'georgetown', 'houston'),
]
GOAT_CHAMPS = 40   # GOAT "end of playoffs, champions only": a round top N like every fleet site
