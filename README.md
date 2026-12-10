# KENYON

fakeronjan WLS ratings for NCAA Division I men's basketball, every season since 1985. The site is [fakeronjan.com/ncaam](https://fakeronjan.com/ncaam/); this repo builds the data behind it (`docs/data/`).

Daily (GitHub Actions): `fetch.py` (current season from ESPN) -> `ratings.py` (ratings after every game day) -> `generate_data.py` (site JSON). Past seasons (`data/games_hist.csv.gz`, `data/teams_hist.csv`) come from Sports Reference and SportsDataverse, merged and checked in the ncaab-research workspace.
