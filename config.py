"""The only file that differs between the KENYON (men) and HOLDSCLAW (women) repos."""
MODEL = 'KENYON'
G = 'men'
ESPN = 'mens-college-basketball'
PAGE = 'ncaam'
WINDOW, PRIOR_W, CAP = 300, 0.15, 35.0   # tuned 12/6/2026 (ncaab-research/engine/tune_men_r2.csv)
# Short-season tags (copy pending Ronjan's approval)
DISRUPTED = {
    '2020': {'tag': 'COVID', 'category': 'covid',
             'note': 'The 2019-20 season ended on March 12, 2020, when the NCAA tournament was cancelled'},
    '2021': {'tag': 'COVID', 'category': 'covid',
             'note': 'The 2020-21 season started late (November 25) with shorter schedules, and the whole NCAA tournament was played in Indiana'},
}
D1_ONLY_RECORDS_THROUGH = 1992   # men 1985-92: Sports Reference lists only D1 opponents
