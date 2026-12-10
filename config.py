"""The only file that differs between the KENYON (men) and HOLDSCLAW (women) repos."""
MODEL = 'KENYON'
G = 'men'
ESPN = 'mens-college-basketball'
PAGE = 'ncaam'
WINDOW, PRIOR_W, CAP = 300, 0.15, 35.0   # tuned 12/6/2026 (ncaab-research/engine/tune_men_r2.csv)
