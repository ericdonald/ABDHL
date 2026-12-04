"""""""""""
Customer Tables Module

Notes: Builds the tables and figure of the customer-IV draft (Specifications/Customer_IV/draft_customer_iv_section.tex) from the saved
    outputs of Customer_IV. No estimation, and no number is typed: every number quoted in the text is a macro (\\civ..., \\tm...,
    \\siv...) written here.

    Table E1  customers' greening -> supplier (paper Table 2: Poisson, Poisson IV, first stage, 2SLS; the nine-column version is used for E3)           Results/Tables/Customer_IV.tex, Customer_IV_macros.tex
    Table E3  the same for suppliers' greening -> customer            Specifications/Customer_IV/exploratory/Supplier_IV.tex, Results/Tables/Supplier_IV_macros.tex
    Table E2  timing of both directions (Section 2)                   Specifications/Customer_IV/exploratory/Timing_both.tex, Results/Tables/Timing_macros.tex
    Figure E1 timing of both directions                               Results/Figures/timing_both.pdf

"""""""""""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE = '1990-1994'
COLS = range(1, 10)
HS = [0, 1, 2, 4, 6, 8, 12, 16, 20]
FMIN = 10.0
BLUE, ORANGE, INK, INK2, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df'
FIG_COLS = [('cs', 'Customers\u2019 greening \u2192 supplier\n(travels upstream; Table 2)', BLUE),
            ('sc', 'Suppliers\u2019 greening \u2192 customer\n(travels downstream)', ORANGE)]



CLAIMS = []


def claim(cond_fn, msg):
    """A statement of the draft's text that the generated numbers must support. If it fails the draft's wording needs another look: the
    failure is printed and kept in CLAIMS (the tables and macros are still written)."""
    try:
        ok = bool(cond_fn())
    except Exception as ex:
        ok, msg = False, f'{msg} ({type(ex).__name__}: {ex})'
    if not ok:
        CLAIMS.append(msg)
        print(f'TEXT CHECK FAILED: {msg}', flush=True)


def p3(x):
    return '$<$0.001' if x < 0.0005 else f'{x:.3f}'


def star(p):
    "Significance stars from the p-value shown in brackets (or from coefficient / s.e. where no p-value is shown)."
    return '^{***}' if p < 0.01 else ('^{**}' if p < 0.05 else ('^{*}' if p < 0.10 else ('^{\\dagger}' if p < 0.15 else '')))


def n(x):
    return f'{int(round(x)):,}'


def g3(x):
    return f'{x:.3g}' if abs(x) < 0.1 else f'{x:.2f}'


def tabular(C, S, xlabel, se_row, akm_rows, unit_label, partner_label, cols=None, short=False):
    """Tabular for one direction (C, S: explore39-format coefficient and column tables) in the order of cols (estimation columns 1-9; se_row and
    akm_rows are given in that order). short=True: the paper's Table 2 (Poisson, Poisson IV, Poisson reduced form, OLS first stage, 2SLS; no reduced form, no fixed-effect rows)."""
    cols = list(cols or COLS)
    def cf(col, term, k='coef'):
        r = C[(C.column == col) & (C.term == term)]
        return float(r[k].iloc[0]) if len(r) else np.nan

    def cell_row(label, term, with_p):
        c, se, pp = [], [], []
        for k in cols:
            v = cf(k, term)
            if np.isnan(v):
                c.append(''); se.append(''); pp.append('')
            else:
                pk = S.at[k, 'p_x'] if (term == 'x' and k in (4, 9, 11)) else cf(k, term, 'p')
                if not with_p:                                   # no bracketed p-value: normal p from coefficient / s.e.
                    pk = 2 * (1 - stats.norm.cdf(abs(v / cf(k, term, 'se'))))
                c.append(f'${v:.3f}{star(pk)}$'); se.append(f'({cf(k, term, "se"):.3f})')
                pp.append(f'[{p3(pk)}]')
        out = [f'{label} & ' + ' & '.join(c) + ' \\\\', ' & ' + ' & '.join(se) + ' \\\\']
        if with_p:
            out.append(' & ' + ' & '.join(pp) + ' \\\\')
        return out

    def line(label, vals):
        return f'{label} & ' + ' & '.join(vals) + ' \\\\'

    firm = [k <= 5 for k in cols]
    nf = sum(firm)
    DEP = {1: '$P^{g}$', 2: '$X$', 3: '$P^{g}$', 4: '$P^{g}$', 5: '$P^{g}/P$', 6: '$P^{g}$', 7: '$X$', 8: '$P^{g}$', 9: '$P^{g}$', 10: '$P^{g}/P$', 11: '$P^{g}$'}
    EST = {1: 'Poisson', 2: 'OLS first stage', 3: 'Poisson reduced form', 4: 'Poisson IV', 5: '2SLS', 6: 'Poisson', 7: 'OLS first stage', 8: 'Poisson reduced form', 9: 'Poisson IV', 10: '2SLS', 11: 'Poisson IV'}
    yes = lambda m: ['Yes' if b else 'No' for b in m]
    if short:
        L = [f'\\begin{{tabular}}{{l*{{{len(cols)}}}{{c}}}}', '\\toprule',
             *([] if nf == len(cols) else [f' & \\multicolumn{{{nf}}}{{c}}{{Firm level}} & \\multicolumn{{{len(cols) - nf}}}{{c}}{{Sector level}} \\\\',
                                           f'\\cmidrule(lr){{2-{nf + 1}}}\\cmidrule(lr){{{nf + 2}-{len(cols) + 1}}}']),
             line('', [f'({m + 1})' for m in range(len(cols))]),
             line('Dependent variable', [DEP[k] for k in cols]),
             line('Estimator', [EST[k] for k in cols]),
             '\\midrule']
    else:
        L = ['\\begin{tabular}{l*{9}{c}}', '\\toprule',
             ' & \\multicolumn{5}{c}{Firm level} & \\multicolumn{4}{c}{Sector level} \\\\',
             '\\cmidrule(lr){2-6}\\cmidrule(lr){7-10}',
             line('', [f'({k})' for k in COLS]),
             line('Dependent variable', [DEP[k] for k in COLS]),
             line('Estimator', ['Poisson', 'OLS', 'Poisson', 'Poisson', '2SLS', 'Poisson', 'OLS', 'Poisson', 'Poisson']),
             line('Role', ['No IV', 'First', 'Reduced', 'IV', 'IV', 'No IV', 'First', 'Reduced', 'IV']),
             line('', ['', 'stage', 'form', '', '', '', 'stage', 'form', '']),
             '\\midrule']
    L += cell_row(xlabel, 'x', True)
    L += cell_row('Instrument, $Z$', 'z', True)
    L += cell_row('Own predicted green share, $O$', 'own', False)
    pick = lambda vals_by_k: [vals_by_k.get(k, '') for k in cols]
    L += ['\\midrule',
          line('Standard errors', se_row),
          *[line(lab, pick({5: val}) if isinstance(val, str) else val) for lab, val in akm_rows],
          line('First-stage F', pick({4: f'{S.at[4, "F"]:.1f}', 5: f'{S.at[5, "F"]:.1f}'})),
          '\\midrule']
    if not short:
        L += [line('Link intensity $\\times$ period', ['Yes'] * 9),
              line('Firm effects', yes(firm)),
              line('Sector effects', yes([not b for b in firm])),
              line('Year effects', ['Yes'] * 9),
              line('Sector $\\times$ year effects', ['No'] * 9),
              '\\midrule']
    L += [line('Pseudo $R^{2}$', [f'{S.at[k, "pseudo_r2"]:.3f}' if pd.notna(S.at[k, 'pseudo_r2']) else '' for k in cols]),
          line('Within $R^{2}$', [f'{S.at[k, "within_r2"]:.3f}' if pd.notna(S.at[k, 'within_r2']) else '' for k in cols]),
          *([] if short else [line('Mean dep.\\ variable', [g3(S.at[k, 'mean_dep']) for k in cols])]),
          line('Observations', [n(S.at[k, 'N']) for k in cols]),
          *([] if short else [line(unit_label, [n(S.at[k, 'units']) for k in cols]),
                              line(partner_label, [n(S.at[k, 'customers']) if k <= 5 else '' for k in cols])]),
          '\\bottomrule', '\\end{tabular}']
    return L


def customer_table(OUT, TAB):
    "Table E1 (customers' greening -> supplier) and the macros for every number quoted in the text."
    C = pd.read_csv(OUT / 'table_e1_coefs.csv')
    S = pd.read_csv(OUT / 'table_e1_stats.csv').set_index('column')
    a = pd.read_csv(OUT / 'table_e1_akm.csv').iloc[0]
    x = pd.read_csv(OUT / 'table_e1_inputs.csv').iloc[0]

    def cf(col, term, k='coef'):
        r = C[(C.column == col) & (C.term == term)]
        return float(r[k].iloc[0]) if len(r) else np.nan

    # the nine columns must be one sample (the AKM0 and reshuffle runs use the Poisson sample of column 1)
    assert int(a.N) == int(S.at[1, 'N']) == int(x.N) == int(S.at[5, 'N'])
    assert abs(S.at[5, 'F'] - a.lin_F) <= 1e-3 * max(1, abs(a.lin_F)), 'column 5 first-stage F differs from the AKM0 run'

    ORDER = [1, 3, 4, 2, 5]                  # firm level only: Poisson, Poisson reduced form, Poisson IV | OLS first stage, 2SLS (David, Nov 24, 2026: reduced form before the IV)
    SE = {1: 'Supplier', 2: 'Supplier', 3: 'Supplier', 4: 'Bootstrap', 5: 'Supplier', 6: 'Sector', 8: 'Sector', 11: 'Bootstrap'}
    L = tabular(C, S, "Customers' green share, $X$", [SE[k] for k in ORDER],
                [('AKM0 p, sector-grouped shocks', [p3(a.p_akm0) if k == 5 else '' for k in ORDER]),
                 ('AKM0 p, customer shocks', [p3(a.p_akm0_firmclusters) if k == 5 else '' for k in ORDER])]
                + ([('AKM0 p, CPC-class shocks', [p3(a.p_akm0_class) if k == 5 else '' for k in ORDER])] if 'p_akm0_class' in a else []),
                'Suppliers / sectors', 'Main customers', cols=ORDER, short=True)
    TAB.mkdir(parents=True, exist_ok=True)
    head = '% Generated by Customer_Tables.customer_table from output/table_e1_*.csv. Do not edit by hand.\n'
    (TAB / 'Customer_IV.tex').write_text(head + '\n'.join(L) + '\n')

    pct = lambda b: f'{100 * (np.exp(b) - 1):.0f}'
    mac = {
        'civRejectRate': f'{100 * x.reject_rate_supplier_cluster:.0f}',
        'civReshuffleDraws': n(x.reshuffle_draws),
        'civMatchedShare': f'{100 * x.matched_share_base:.0f}',
        'civFirmOLS': f'{cf(1, "x"):.2f}', 'civFirmOLSpct': pct(cf(1, 'x')),
        'civFirmFS': f'{cf(2, "z"):.2f}', 'civFirmF': f'{S.at[2, "F"]:.1f}',
        'civFirmRF': f'{cf(3, "z"):.2f}', 'civFirmRFp': p3(cf(3, 'z', 'p')),
        'civFirmIV': f'{cf(4, "x"):.2f}', 'civFirmIVpct': pct(cf(4, 'x')), 'civFirmIVp': p3(S.at[4, 'p_x']),
        'civFirmLinPP': f'{cf(5, "x"):.2f}', 'civFirmLinF': f'{S.at[5, "F"]:.1f}',
        'civFirmAKMsec': p3(a.p_akm0), 'civFirmAKMfirm': p3(a.p_akm0_firmclusters), 'civEffShocks': f'{a.eff_clusters:.0f}',
        **({'civFirmAKMclass': p3(a.p_akm0_class), 'civEffClass': f'{a.eff_class:.0f}', 'civFirmAKMclassThree': p3(a.p_akm0_class3),
            'civEffClassThree': f'{a.eff_class3:.0f}'} if 'p_akm0_class' in a else {}),
        'civNsup': n(S.at[1, 'units']), 'civNsupyr': n(S.at[1, 'N']), 'civNcust': n(S.at[1, 'customers']),
    }
    (TAB / 'Customer_IV_macros.tex').write_text(head + '\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in mac.items()) + '\n')



def supplier_table(OUT, TAB, EXP=None):
    "Table E3: Table E1's nine columns for suppliers' greening -> customer (Customer_IV.Table_E3)."
    if not (OUT / 'table_e3_coefs.csv').exists():
        return
    C = pd.read_csv(OUT / 'table_e3_coefs.csv')
    S = pd.read_csv(OUT / 'table_e3_stats.csv').set_index('column')
    a = pd.read_csv(OUT / 'table_e3_akm.csv').iloc[0]
    if str(S.at[9, 'converged']) != 'True':                        # GMM did not converge: leave column 9 blank (see the table notes)
        C = C[C.column != 9]

    def cf(col, term, k='coef'):
        r = C[(C.column == col) & (C.term == term)]
        return float(r[k].iloc[0]) if len(r) else np.nan
    assert abs(a.lin_pp - cf(5, 'x')) < 1e-6 * max(1, abs(cf(5, 'x'))) and int(a.N) == int(S.at[5, 'N']) == int(S.at[1, 'N'])
    L = tabular(C, S, "Suppliers' green content, $X$",
                ['Customer', 'Customer', 'Customer', 'Bootstrap', 'Customer', 'Sector', 'Sector', 'Sector', 'Sector'],
                [('AKM0 p, supplier-sector shocks', p3(a.p_akm0)), ('Effective no. of shocks', f'{a.eff_shocks:.1f}')],
                'Customers / sectors', 'Main supplier sectors')
    head = '% Generated by Customer_Tables.supplier_table from output/table_e3_*.csv. Do not edit by hand.\n'
    ((EXP or TAB) / 'Supplier_IV.tex').write_text(head + '\n'.join(L) + '\n')
    pv = lambda k: S.at[k, 'p_x'] if k in (4, 9) else cf(k, 'x', 'p')
    # text: no-IV association insignificant at both levels; unweighted first stages weak; column 5's first stage negative
    claim(lambda: pv(1) > 0.10 and pv(6) > 0.10 and S.at[2, 'F'] < 10 and S.at[7, 'F'] < 10 and a.rf_pp / a.lin_pp < 0, 'Table E3: no-IV association insignificant, unweighted first stages weak and column 5 first stage negative')
    assert abs(S.at[5, 'F'] - a.lin_F_firm) < 1e-6 * a.lin_F_firm
    t1 = pd.read_csv(OUT / 'timing_both.csv').query("direction == 'sc' and h == 1").iloc[0]
    assert int(t1.units_lin) == int(S.at[1, 'units']) and int(t1.N_lin) == int(S.at[1, 'N'])   # text: Figure E1's firms at h = 1
    mac = {
        'sivFirmOLS': f'{cf(1, "x"):.2f}', 'sivFirmOLSp': p3(pv(1)),
        'sivFirmFS': f'{cf(2, "z"):.2f}', 'sivFirmF': f'{S.at[2, "F"]:.1f}',
        'sivFirmRF': f'{cf(3, "z"):.2f}', 'sivFirmRFp': p3(cf(3, 'z', 'p')),
        'sivFirmIV': f'{cf(4, "x"):.2f}', 'sivFirmIVp': p3(pv(4)),
        'sivFirmLinPP': f'{cf(5, "x"):.2f}', 'sivFirmLinp': p3(pv(5)), 'sivFirmAKM': p3(a.p_akm0),
        'sivEffShocks': f'{a.eff_shocks:.0f}', 'sivShockT': f'{a.lin_F_shock:.1f}',
        'sivFirmLinFS': f'{a.rf_pp / a.lin_pp:.2f}', 'sivFirmLinF': f'{a.lin_F_firm:.1f}',
        'sivNfirm': n(S.at[1, 'units']), 'sivNfirmyr': n(S.at[1, 'N']),
        'sivSecOLS': f'{cf(6, "x"):.3f}', 'sivSecOLSp': p3(pv(6)), 'sivSecFS': f'{cf(7, "z"):.2f}', 'sivSecF': f'{S.at[7, "F"]:.1f}',
        'sivSecRF': f'{cf(8, "z"):.3f}', 'sivSecRFp': p3(cf(8, 'z', 'p')), 'sivSecIV': f'{cf(9, "x"):.3f}', 'sivSecIVp': p3(pv(9)),
        'sivNsec': n(S.at[6, 'units']), 'sivNsecyr': n(S.at[6, 'N']),
    }
    mac = {k: ('$-$' + v[1:] if v.startswith('-') else v) for k, v in mac.items()}
    (TAB / 'Supplier_IV_macros.tex').write_text(head + '\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in mac.items()) + '\n')


HEAD_T = '% Generated by Customer_Tables.timing_table from output/timing_both.csv and output/timing_coverage.csv. Do not edit by hand.\n'


def fm(x, d):
    s = f'{x:.{d}f}'
    if float(s) == 0:
        s = s.lstrip('-')
    return s.replace('-', '$-$')


def star_z(b, se):
    z = abs(b / se)
    return '^{***}' if z > 2.576 else ('^{**}' if z > 1.96 else ('^{*}' if z > 1.645 else ''))


def pv(p):
    return '$<$0.001' if p < 0.0005 else f'{p:.3f}'


def timing_table(OUT, TAB, EXP=None):
    "Table E2 (timing of both directions) and the macros for every number quoted in Section 2."
    d = pd.read_csv(OUT / 'timing_both.csv')
    cov = pd.read_csv(OUT / 'timing_coverage.csv').iloc[0]
    Q = {dr: d[d.direction == dr].set_index('h').copy() for dr in ('cs', 'sc')}
    for q in Q.values():
        q['fs'] = q.rf_pp / q.lin_pp
        q['ok'] = (q.lin_F_firm >= FMIN) & (q.fs > 0)
        q['p_lin'] = 2 * (1 - stats.norm.cdf(np.abs(q.lin_pp / q.lin_se_akm)))
    L = [HEAD_T, rf'\begin{{tabular}}{{l*{{{len(HS)}}}{{c}}}}', r'\toprule',
         r" & \multicolumn{" + str(len(HS)) + r"}{c}{Horizon $h$ (years from the end of the partners' window to the outcome year)} \\",
         r'\cmidrule(lr){2-' + str(len(HS) + 1) + '}', ' & ' + ' & '.join(f'$h={h}$' for h in HS) + r' \\', r'\midrule']
    for dr, title in [('cs', "A. Customers' greening $\\rightarrow$ supplier (Compustat customer links)"),
                      ('sc', "B. Suppliers' greening $\\rightarrow$ customer (input--output green content of inputs)")]:
        q = Q[dr]
        lin = [f"${fm(q.loc[h, 'lin_pp'], 2).replace('$', '')}{star_z(q.loc[h, 'lin_pp'], q.loc[h, 'lin_se_akm'])}$" if q.loc[h, 'ok'] else '--' for h in HS]
        lse = [f"({fm(q.loc[h, 'lin_se_akm'], 2)})" if q.loc[h, 'ok'] else '' for h in HS]
        rf = [f"${fm(q.loc[h, 'rf_pp'], 2).replace('$', '')}{star_z(q.loc[h, 'rf_pp'], q.loc[h, 'rf_se_akm'])}$" for h in HS]
        rse = [f"({fm(q.loc[h, 'rf_se_akm'], 2)})" for h in HS]
        L += [rf'\multicolumn{{{len(HS) + 1}}}{{l}}{{\textit{{{title}}}}} \\', r'\addlinespace[2pt]',
              r'\quad 2SLS (pp per SD of $X$) & ' + ' & '.join(lin) + r' \\', r' & ' + ' & '.join(lse) + r' \\',
              r'\quad Reduced form (pp per SD of $Z$) & ' + ' & '.join(rf) + r' \\', r' & ' + ' & '.join(rse) + r' \\',
              r'\quad First stage (SD of $X$ per SD of $Z$) & ' + ' & '.join(fm(q.loc[h, 'fs'], 2) for h in HS) + r' \\',
              r'\quad First-stage F & ' + ' & '.join(f"{q.loc[h, 'lin_F_firm']:.1f}" for h in HS) + r' \\',
              r'\quad AKM0 p-value, zero effect & ' + ' & '.join(pv(q.loc[h, 'p_akm0']) for h in HS) + r' \\',
              r'\quad Firm-years & ' + ' & '.join(f"{int(q.loc[h, 'N_lin']):,}" for h in HS) + r' \\',
              r'\quad Firms & ' + ' & '.join(f"{int(q.loc[h, 'units_lin'])}" for h in HS) + r' \\', r'\addlinespace[3pt]']
    L += [r'\bottomrule', r'\end{tabular}']
    ((EXP or TAB) / 'Timing_both.tex').write_text('\n'.join(L) + '\n')

    cs, sc = Q['cs'], Q['sc']
    H = range(0, 21)
    contig = lambda q, cond: max(h for h in H if all(cond(q, k) for k in range(0, h + 1)))
    cs_hi = contig(cs, lambda q, k: q.loc[k, 'ok'] and q.loc[k, 'p_lin'] < 0.10)
    cs_akm0_hi = contig(cs, lambda q, k: q.loc[k, 'p_akm0'] < 0.10)
    cs_shown = [h for h in H if cs.loc[h, 'ok']]
    sc_shown = [h for h in H if sc.loc[h, 'ok']]
    sc_blank = [h for h in H if not sc.loc[h, 'ok']]
    cs_blank = [h for h in H if not cs.loc[h, 'ok']]
    sc_neg = [h for h in sc_blank if sc.loc[h, 'fs'] < 0]               # hidden: first stage of the wrong sign
    sc_weak = [h for h in sc_blank if sc.loc[h, 'lin_F_firm'] < FMIN]    # hidden: first-stage F below 10
    sc_sig = [h for h in sc_shown if sc.loc[h, 'p_lin'] < 0.10]
    sc_akm = [h for h in sc_shown if sc.loc[h, 'p_akm0'] < 0.10]
    # text: each series is one contiguous run of horizons (customers from h = 0, suppliers to h = 20)
    claim(lambda: cs_blank == list(range(min(cs_blank), 21)), f'customer side: horizons without a usable first stage are not one run to h = 20: {cs_blank}')
    claim(lambda: sc_blank == list(range(0, max(sc_blank) + 1)), f'supplier side: horizons without a usable first stage are not one run from h = 0: {sc_blank}')
    claim(lambda: all(cs.loc[h, 'fs'] > 0 for h in cs_blank), 'customer side: hidden horizons are not only those with a weak first stage')
    claim(lambda: set(sc_neg) | set(sc_weak) == set(sc_blank), 'supplier side: hidden horizons are not only negative or weak first stages')
    sc_pos = [h for h in sc_shown if sc.loc[h, 'lin_pp'] > 0]
    sc_akm_bounded = [h for h in sc_akm if sc.loc[h, 'lin_kind90'] == 'bounded']
    sc_akm_rays = [h for h in sc_akm if sc.loc[h, 'lin_kind90'] == 'two rays']
    # text: the supplier-side estimates are negative at the horizons where AKM0 rejects zero, and at most of the others
    claim(lambda: all(sc.loc[h, 'lin_pp'] < 0 for h in sc_akm) and len(sc_pos) < len(sc_shown) / 2, 'supplier side: estimates are not negative where AKM0 rejects zero and at most horizons')
    claim(lambda: set(sc_akm_bounded) | set(sc_akm_rays) == set(sc_akm), 'supplier side: a 90% AKM0 set is neither bounded nor two rays')
    def runs(xs):                                                        # e.g. [5, 18, 19] -> 5 and 18--19 (math mode)
        if not xs:
            return 'none'
        bl = np.split(np.array(xs), np.where(np.diff(xs) > 1)[0] + 1)
        r = [f'{b[0]}' if len(b) == 1 else f'{b[0]}\\text{{--}}{b[-1]}' for b in bl]
        return r[0] if len(r) == 1 else ', '.join(r[:-1]) + '\\text{ and }' + r[-1]
    rng = lambda xs: (f'{min(xs)}' if min(xs) == max(xs) else f'{min(xs)}\\text{{--}}{max(xs)}') if xs else 'none'   # used in math mode
    claim(lambda: all(cs.loc[h, 'lin_pp'] > 0 for h in cs_shown), 'customer side: estimates are not positive at every reported horizon')
    M = {
        'tmCSlinOne': f"{cs.loc[1, 'lin_pp']:.2f}", 'tmCSseOne': f"{cs.loc[1, 'lin_se_akm']:.2f}",
        'tmCSpOne': f"{cs.loc[1, 'p_akm0']:.3f}",
        'tmCSlinFour': f"{cs.loc[4, 'lin_pp']:.2f}", 'tmCSlinEight': f"{cs.loc[8, 'lin_pp']:.2f}",
        'tmCSlinSixteen': f"{cs.loc[16, 'lin_pp']:.2f}",
        'tmCSsigHi': str(cs_hi), 'tmCSakmHi': str(cs_akm0_hi), 'tmCSshownHi': str(max(cs_shown)), 'tmCSblankLo': str(min(cs_blank)),
        'tmCSFone': f"{cs.loc[1, 'lin_F_firm']:.1f}", 'tmCSshockT': f"{cs.loc[1, 'lin_F_shock']:.1f}",
        'tmCSfirms': str(int(cs.loc[1, 'units_lin'])), 'tmSCfirms': str(int(sc.loc[1, 'units_lin'])),
        'tmSCblank': rng(sc_blank), 'tmSCneg': rng(sc_neg), 'tmSCweak': rng(sc_weak), 'tmSCshownLo': str(min(sc_shown)),
        'tmSCakmSig': runs(sc_akm), 'tmSCakmBounded': runs(sc_akm_bounded), 'tmSCakmRays': runs(sc_akm_rays), 'tmSCpos': runs(sc_pos), 'tmSCsig': runs(sc_sig),
        'tmSClinSixteen': f"{sc.loc[16, 'lin_pp']:.2f}", 'tmSCseSixteen': f"{sc.loc[16, 'lin_se_akm']:.2f}",
        'tmSCpSixteen': f"{sc.loc[16, 'p_akm0']:.3f}",
        'tmCovSales': f'{100 * round(float(cov.median_sales_share), 4):.2f}', 'tmCovInputs': f'{cov.median_pct_inputs:.1f}',
    }
    M = {k: ('$-$' + v[1:] if v.startswith('-') else v) for k, v in M.items()}
    (TAB / 'Timing_macros.tex').write_text(HEAD_T + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in M.items()))


def timing_figure(OUT, FIG, src='timing_both.csv', cols=None, name='timing_both', vline='cs'):
    "Figure E1: both directions, 2SLS impulse responses on one horizon axis and one vertical scale (shock-level 68 / 90 percent bands)."
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = pd.read_csv(OUT / src).sort_values('h')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=True)
    for ax, (dr, title, col) in zip(axes, cols or FIG_COLS):
        q = d[d.direction == dr]
        h = q.h.to_numpy()
        ok = ((q.lin_F_firm >= FMIN) & (q.rf_pp / q.lin_pp > 0)).to_numpy()
        if src == 'timing_both.csv':
            claim(lambda: np.all(np.diff(np.flatnonzero(ok)) == 1), f'figure: {dr} horizons shown are not one contiguous run: {list(h[ok])}')
        b = np.where(ok, q.lin_pp, np.nan)
        se = np.where(ok, q.lin_se_akm, np.nan)
        for zc, al in [(1.645, 0.16), (1.0, 0.34)]:
            ax.fill_between(h, b - zc * se, b + zc * se, color=col, alpha=al, lw=0)
        ax.plot(h, b, color=col, lw=2)
        ax.plot(h[ok], b[ok], ls='none', marker='o', ms=5, color=col, zorder=3)
        ax.axhline(0, color=INK2, lw=0.7)
        if dr == vline:                                                 # h = 1 is Table E1 (customer direction only)
            ax.axvline(1, color=INK2, lw=0.8, ls=':')
        ax.set_title(title, fontsize=10.5, color=INK, loc='left')
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.set_xlim(-0.6, 20.6)
        ax.set_xticks(range(0, 21, 2))
        ax.tick_params(labelsize=8, colors=INK2)
        for s_ in ['top', 'right']:
            ax.spines[s_].set_visible(False)
        for s_ in ['left', 'bottom']:
            ax.spines[s_].set_color('#c9c8c3')
    axes[0].set_ylabel('2SLS: pp of green share per SD', fontsize=8.8, color=INK2)
    fig.supxlabel('horizon h: years from the end of the partners’ five-year window to the outcome year' + (' (h = 1 is Table 2)' if vline else ''),
                  fontsize=8.8, color=INK2)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.png', dpi=170)
    fig.savefig(FIG / f'{name}.pdf')


IO_COLS = {'A': [('ci', 'Customers\u2019 greening \u2192 supplier\n(input-output table, direct weights)', BLUE),
                 ('si', 'Suppliers\u2019 greening \u2192 customer\n(input-output table, direct weights)', ORANGE)],
           'Ac': [('ci', 'Customers\u2019 greening \u2192 supplier\n(input-output table of the outcome year, direct)', BLUE),
                  ('si', 'Suppliers\u2019 greening \u2192 customer\n(input-output table of the outcome year, direct)', ORANGE)],
           'L': [('ci', 'Customers\u2019 greening \u2192 supplier\n(input-output table, Leontief inverse)', BLUE),
                 ('si', 'Suppliers\u2019 greening \u2192 customer\n(input-output table, Leontief inverse)', ORANGE)]}


def io_timing(OUT, TAB, FIG):
    "Timing of both directions with the sector-level input-output network in both (timing_io_{A,L}.csv): figures and text macros."
    mac = {}
    for net, suf in (('A', ''), ('L', ''), ('A', '_linked'), ('Ac', '')):
        f = OUT / f'timing_io_{net}{suf}.csv'
        if not f.exists():
            continue
        cols = IO_COLS[net] if not suf else [(dr, t.replace('(input-output table, direct weights)', '(input-output table, direct weights;\nsuppliers with Compustat customer links only)'), c) for dr, t, c in IO_COLS[net]]
        timing_figure(OUT, FIG, src=f.name, cols=cols, name=f'timing_io_{net}{suf}', vline=None)
        net = net + ('lk' if suf else '')
        d = pd.read_csv(f)
        for dr, tag in (('ci', 'Ci'), ('si', 'Si')):
            q = d[d.direction == dr].set_index('h')
            ok = (q.lin_F_firm >= FMIN) & (q.rf_pp / q.lin_pp > 0)
            sh = [h for h in q.index if ok[h]]
            k = f'io{net}{tag}'
            mac[k + 'Lo'] = str(min(sh)) if sh else 'none'
            mac[k + 'Hi'] = str(max(sh)) if sh else 'none'
            if 1 in q.index:
                mac[k + 'One'] = f'{q.at[1, "lin_pp"]:.2f}'
            mac[k + 'Four'] = f'{q.at[4, "lin_pp"]:.2f}'
            mac[k + 'PFour'] = p3(q.at[4, 'p_akm0'])
            mac[k + 'FFour'] = f'{q.at[4, "lin_F_firm"]:.1f}'
            mac[k + 'AKMmin'] = p3(q.loc[sh, 'p_akm0'].min()) if sh else 'none'
            mac[k + 'AKMsig'] = runs_text([h for h in sh if q.at[h, 'p_akm0'] < 0.10])
            mac[k + 'Eff'] = f'{q.loc[sh, "lin_F_shock"].median():.1f}' if sh else 'none'
            mac[k + 'Firms'] = n(q.at[4, 'units_lin'])
            mac[k + 'PosHi'] = str(max([h for h in sh if q.at[h, 'lin_pp'] > 0], default=-1)) if sh else 'none'
            mac[k + 'Shown'] = str(len(sh))
            mac[k + 'MinB'] = f'{q.loc[sh, "lin_pp"].min():.2f}' if sh else 'none'
            mac[k + 'MaxB'] = f'{q.loc[sh, "lin_pp"].max():.2f}' if sh else 'none'
    if mac:
        (TAB / 'Timing_IO_macros.tex').write_text('% Generated by Customer_Tables.io_timing. Do not edit by hand.\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))


def sector_timing(OUT, TAB, FIG):
    "Timing of both directions with sectors as the units and the sector-level input-output network (timing_sector_{A,L}.csv): figures and macros."
    mac = {}
    for net, nm in (('A', 'direct weights'), ('L', 'Leontief inverse')):
        f = OUT / f'timing_sector_{net}.csv'
        if not f.exists():
            continue
        cols = [('sci', f'Customer sectors\u2019 greening \u2192 sector\n(sector-level input-output table, {nm})', BLUE),
                ('ssi', f'Supplier sectors\u2019 greening \u2192 sector\n(sector-level input-output table, {nm})', ORANGE)]
        timing_figure(OUT, FIG, src=f.name, cols=cols, name=f'timing_sector_{net}', vline=None)
        d = pd.read_csv(f)
        for dr, tag in (('sci', 'Ci'), ('ssi', 'Si')):
            q = d[d.direction == dr].set_index('h')
            ok = (q.lin_F_firm >= FMIN) & (q.rf_pp / q.lin_pp > 0)
            sh = [h for h in q.index if ok[h]]
            k = f'sec{net}{tag}'
            mac[k + 'Lo'] = str(min(sh)) if sh else 'none'
            mac[k + 'Hi'] = str(max(sh)) if sh else 'none'
            for h_, w_ in ((1, 'One'), (4, 'Four'), (8, 'Eight')):
                mac[k + w_] = f'{q.at[h_, "lin_pp"]:.2f}'
            mac[k + 'PFour'] = p3(q.at[4, 'p_akm0']); mac[k + 'FFour'] = f'{q.at[4, "lin_F_firm"]:.1f}'
            mac[k + 'AKMmin'] = p3(q.loc[sh, 'p_akm0'].min()) if sh else 'none'
            mac[k + 'AKMsig'] = runs_text([h for h in sh if q.at[h, 'p_akm0'] < 0.10])
            mac[k + 'Units'] = n(q.at[4, 'units_lin']); mac[k + 'Shown'] = str(len(sh))
            mac[k + 'MinB'] = f'{q.loc[sh, "lin_pp"].min():.2f}' if sh else 'none'
            mac[k + 'MaxB'] = f'{q.loc[sh, "lin_pp"].max():.2f}' if sh else 'none'
    if mac:
        (TAB / 'Timing_Sector_macros.tex').write_text('% Generated by Customer_Tables.sector_timing. Do not edit by hand.\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))


def segment_timing(OUT, TAB, FIG):
    "Both directions from the Compustat segment links: customers -> supplier (as Figure E1) and suppliers -> customer with the links inverted (timing_reverse.csv)."
    f = OUT / 'timing_reverse.csv'
    if not (f.exists() and (OUT / 'timing_both.csv').exists()):
        return
    a = pd.read_csv(OUT / 'timing_both.csv'); a = a[a.direction == 'cs']
    r = pd.read_csv(f).assign(direction='sc')
    pd.concat([a, r], ignore_index=True).to_csv(OUT / 'timing_segments.csv', index=False)
    cols = [('cs', 'Customers\u2019 greening \u2192 supplier\n(Compustat segment links)', BLUE),
            ('sc', 'Suppliers\u2019 greening \u2192 customer\n(Compustat segment links, inverted)', ORANGE)]
    timing_figure(OUT, FIG, src='timing_segments.csv', cols=cols, name='timing_segments', vline='cs')
    q = r.set_index('h')
    ok = (q.lin_F_firm >= FMIN) & (q.rf_pp / q.lin_pp > 0)
    sh = [h for h in q.index if ok[h]]
    mac = {'segUnits': n(q.at[4, 'units_lin']), 'segObs': n(q.at[4, 'N_lin']), 'segLo': str(min(sh)) if sh else 'none', 'segHi': str(max(sh)) if sh else 'none',
           'segFFour': f'{q.at[4, "lin_F_firm"]:.1f}', 'segFTwelve': f'{q.at[12, "lin_F_firm"]:.1f}',
           'segTwelve': f'{q.at[12, "lin_pp"]:.2f}', 'segTwenty': f'{q.at[20, "lin_pp"]:.2f}',
           'segAKMmin': p3(q.loc[sh, 'p_akm0'].min()) if sh else 'none', 'segMinB': f'{q.loc[sh, "lin_pp"].min():.2f}' if sh else 'none',
           'segMaxB': f'{q.loc[sh, "lin_pp"].max():.2f}' if sh else 'none'}
    (TAB / 'Timing_Segments_macros.tex').write_text('% Generated by Customer_Tables.segment_timing. Do not edit by hand.\n' + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))


def runs_text(xs):
    if not xs:
        return 'none'
    bl = np.split(np.array(xs), np.where(np.diff(xs) > 1)[0] + 1)
    r = [f'{b[0]}' if len(b) == 1 else f'{b[0]}\\text{{--}}{b[-1]}' for b in bl]
    return r[0] if len(r) == 1 else ', '.join(r[:-1]) + '\\text{ and }' + r[-1]


def st(p):
    "Stars for a text-mode table cell."
    return '' if p != p else ('$^{***}$' if p < 0.01 else ('$^{**}$' if p < 0.05 else ('$^{*}$' if p < 0.10 else ('$^{\\dagger}$' if p < 0.15 else ''))))


def robust_tables(OUT, TAB):
    "Appendix tables of robustness checks of the customer IV (firm and sector level), from robust_lambda.csv, robust_other.csv, robust_loo.csv."
    out = []
    if (OUT / 'robust_lambda.csv').exists():
        r = pd.read_csv(OUT / 'robust_lambda.csv').sort_values('lam')
        L = [r'\begin{tabular}{lcccc}', r'\toprule',
             r'$\lambda$ & First-stage $F$ & IV & 2SLS (pp) & AKM0 $p$ \\', r'\midrule']
        base = r.baseline if 'baseline' in r.columns else (r.lam == 20)
        for (_, x), b in zip(r.iterrows(), base):
            lab = f'{x.lam:g}' + {(True, True): ' (moments, baseline)', (True, False): ' (moments)', (False, True): ' (baseline)',
                                  (False, False): ''}[(bool(x.mom), bool(b))] + (' (no shrinkage)' if x.lam == 0 else '')
            ivp = 2 * (1 - stats.norm.cdf(abs(x.firm_iv / x.firm_iv_se)))
            L.append(f'{lab} & {x.firm_F:.1f} & {x.firm_iv:.2f}{st(ivp)} ({x.firm_iv_se:.2f}) & {x.firm_lin_pp:.2f}{st(x.akm0_sector)} & {p3(x.akm0_sector)} \\\\')
        L += [r'\bottomrule', r'\end{tabular}']
        (TAB / 'Robust_Lambda.tex').write_text('\n'.join(L) + '\n')
        mac = {'rlLamMom': f'{r[r.mom].lam.iloc[0]:g}', 'rlLamBase': f'{r[base.to_numpy()].lam.iloc[0]:g}', 'rlIVmin': f'{r.firm_iv.min():.2f}', 'rlIVmax': f'{r.firm_iv.max():.2f}',
               'rlAKMmin': p3(r.akm0_sector.min()), 'rlAKMmax': p3(r.akm0_sector.max()),
                'rlLinMin': f'{r.firm_lin_pp.min():.2f}', 'rlLinMax': f'{r.firm_lin_pp.max():.2f}'}
        if 'mom_exact' in r.columns:
            mac.update({'rlLamExact': f'{r.mom_exact.iloc[0]:.1f}', 'rlLamCells': n(r.n_cells.iloc[0])})
        out.append(mac)
    if (OUT / 'robust_other.csv').exists():
        r = pd.read_csv(OUT / 'robust_other.csv')
        r = r[r.label != 'Outcome years to 2010']                   # not reported
        L = [r'\begin{tabular}{lcccccc}', r'\toprule',
             r' & Suppliers & Firm-years & First-stage $F$ & IV & 2SLS (pp) & AKM0 $p$ \\', r'\midrule']
        for grp, title in [('base', 'Base period'), ('estimator', 'Estimator of the Poisson IV'), ('offset', 'Offset of the Poisson'), ('sample', 'Outcome years'), ('links', 'Link size'), ('network', 'Network in the regressor'), ('shifts', 'Class shifts in the instrument')]:
            L.append(r'\multicolumn{7}{l}{\textit{' + title + r'}} \\')
            for _, x in r[r.group == grp].iterrows():
                lab = x.label.replace('Base period ', '').replace('Outcome years to ', 'Through ').replace('Baseline (links and class mixes 1990-94)', '1990--94 (baseline)')
                lab = lab.replace('1985-89', '1985--89').replace('1990-97', '1990--97').replace("Links of at least ", 'At least ').replace(" percent of the supplier's sales", r'\% of sales')
                lab = {'Poisson IV by GMM instead of the control function': 'GMM instead of control function',
                       'Regressor: links of the window t-5 ... t-1 (instrument: base links)': r'Links of window $t-5,\dots,t-1$ (instrument: 1990--94 links)',
                       'Shifts from all patents (sample firms included)': 'All patents (sample firms included)',
                       'Shifts measured over t-10 ... t-6': r'Shifts over $t-10,\dots,t-6$',
                       'Offset: all patents': 'All patents instead of non-green patents', 'Three-character CPC classes': '3-digit CPC classes'}.get(x.label, lab)
                ivs = f'{x.iv:.2f}{st(x.iv_p)} ({x.iv_se:.2f})' if pd.notna(x.get('iv_se', np.nan)) else f'{x.iv:.2f}'
                lin = '-- & --' if x.group in ('offset', 'estimator') else f'{x.lin_pp:.2f}{st(x.akm0)} & {p3(x.akm0)}'   # the linear columns do not depend on the Poisson offset or estimator
                L.append(f'{lab} & {n(x.units)} & {n(x.N)} & {x.F:.1f} & {ivs} & {lin} \\\\')
        gm = r[r.group == 'estimator']
        if len(gm):
            out.append({'rlGmmIV': f'{gm.iv.iloc[0]:.2f}', 'rlGmmSE': f'{gm.iv_se.iloc[0]:.2f}', 'rlGmmP': p3(gm.iv_p.iloc[0])})
        of = r[r.group == 'offset']
        if len(of):
            out.append({'rlOffIV': f'{of.iv.iloc[0]:.2f}', 'rlOffSE': f'{of.iv_se.iloc[0]:.2f}', 'rlOffP': p3(of.iv_p.iloc[0]), 'rlOffF': f'{of.F.iloc[0]:.1f}'})
        nt = r[r.group == 'network'].iloc[0] if (r.group == 'network').any() else None
        if nt is not None:
            out.append({'rlNetIV': f'{nt.iv:.2f}', 'rlNetLin': f'{nt.lin_pp:.2f}', 'rlNetF': f'{nt.F:.1f}', 'rlNetP': p3(nt.akm0), 'rlNetUnits': n(nt.units), 'rlNetN': n(nt.N)})
        sh = r[r.group == 'shifts']
        if len(sh):
            out.append({'rlShIVmin': f'{sh.iv.min():.2f}', 'rlShIVmax': f'{sh.iv.max():.2f}', 'rlShLinMin': f'{sh.lin_pp.min():.2f}', 'rlShLinMax': f'{sh.lin_pp.max():.2f}',
                        'rlShPmin': p3(sh.akm0.min()), 'rlShPmax': p3(sh.akm0.max()), 'rlShFmin': f'{sh.F.min():.1f}'})
        if (OUT / 'robust_loo.csv').exists():
            q = pd.read_csv(OUT / 'robust_loo.csv')
            rng2 = lambda v, f: (f.format(v.min()) if f.format(v.min()) == f.format(v.max()) else f.format(v.min()) + '--' + f.format(v.max()))
            L.append(f'Dropping one of the {len(q)} customer sectors with the most link weight (range) & {rng2(q.units, "{:,.0f}")} & {rng2(q.N, "{:,.0f}")} & '
                     f'{rng2(q.F, "{:.1f}")} & {rng2(q.iv, "{:.2f}")} & {rng2(q.lin_pp, "{:.2f}")} & {rng2(q.akm0, "{:.3f}")} \\\\')
            out.append({'rlLooN': str(len(q)), 'rlLooMin': f'{q.lin_pp.min():.2f}', 'rlLooMax': f'{q.lin_pp.max():.2f}',
                        'rlLooPmax': p3(q.akm0.max()), 'rlLooPsig': str(int((q.akm0 < 0.10).sum())), 'rlLooFmin': f'{q.F.min():.1f}'})
        L += [r'\bottomrule', r'\end{tabular}']
        (TAB / 'Robust_Other.tex').write_text('\n'.join(L) + '\n')
    mac = {k: v for d in out for k, v in d.items()}
    if mac:
        (TAB / 'Robust_macros.tex').write_text('% Generated by Customer_Tables.robust_tables. Do not edit by hand.\n'
                                               + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))


def robust_shifts_table(OUT, TAB):
    "Appendix table: the instrument with class shifts from different sets of outside patents (Customer_IV.Robustness_Shifts); baseline flagged."
    r = pd.read_csv(OUT / 'robust_shifts.csv')
    assert r.baseline.sum() == 1
    order = ['d', 'all', 'b', 'c', 'a']                             # David, Dec 2, 2026: baseline, then expanding, then shrinking the set
    assert set(r.group) == set(order) and r.set_index('group').at['d', 'baseline']
    r = r.set_index('group').loc[order].reset_index()
    short = {'all': 'All applicants', 'a': '(a) Governments, non-profits and universities',
             'b': '(b) Governments, non-profits, universities and individuals', 'c': '(c) As (b), foreign applicants only',
             'd': '(d) All applicants but U.S. corporations'}
    L = [r'\begin{tabular}{lcccccc}', r'\toprule',
         r'Patents behind the class shifts & Patents (000s) & Green patents (000s) & First-stage $F$ & IV & 2SLS (pp) & AKM0 $p$ \\', r'\midrule']
    for _, x in r.iterrows():
        lab = short[x.group] + (' [baseline]' if x.baseline else '')
        L.append(f"{lab} & {x.patents / 1000:,.0f} & {x.green / 1000:,.1f} & {x.F:.1f} & {x.iv:.2f}{st(x.iv_p)} ({x.iv_se:.2f}) & "
                 f"{x.lin_pp:.2f}{st(x.akm0)} & {p3(x.akm0)} \\\\")
        if x.group == 'd':
            L.append(r'\addlinespace')
    L += [r'\bottomrule', r'\end{tabular}']
    (TAB / 'Robust_Shifts.tex').write_text('% Generated by Customer_Tables.robust_shifts_table. Do not edit by hand.\n' + '\n'.join(L) + '\n')
    mac = {}
    for _, x in r.iterrows():
        k = {'all': 'All', 'a': 'A', 'b': 'B', 'c': 'C', 'd': 'D'}[x.group]
        mac.update({f'rs{k}F': f'{x.F:.1f}', f'rs{k}IV': f'{x.iv:.2f}', f'rs{k}IVp': p3(x.iv_p), f'rs{k}Lin': f'{x.lin_pp:.2f}',
                    f'rs{k}AKM': p3(x.akm0), f'rs{k}Green': f'{x.green / 1000:,.0f}', f'rs{k}Pat': f'{x.patents / 1e6:.1f}'})
    (TAB / 'Robust_Shifts_macros.tex').write_text('% Generated by Customer_Tables.robust_shifts_table. Do not edit by hand.\n'
                                                  + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))


def robust_clean_table(OUT, TAB):
    "Exploratory table: Table 2 under alternative definitions of green patents (Customer_IV.Robustness_Clean)."
    r = pd.read_csv(OUT / 'robust_clean.csv')
    short = {'base': 'Current (Y02E, Y02P, Y02T, B60L)', 'y02p': 'Y02P only', 'broad': 'Current + Y02B + Y02W',
             'nofossil': 'Current $-$ Y02E 20', 'broad_nofossil': 'Current + Y02B + Y02W $-$ Y02E 20'}
    L = [r'\begin{tabular}{lccccccccc}', r'\toprule',
         r'Green patents & All green (000s) & Suppliers & Firm-years & Poisson & Reduced form & First-stage $F$ & IV & 2SLS (pp) & AKM0 $p$ \\', r'\midrule']
    for _, x in r.iterrows():
        L.append(f"{short[x.variant]} & {x.green_patents / 1000:,.1f} & {n(x.units)} & {n(x.N)} & {x.pois:.3f}{st(x.pois_p)} & {x.rf:.3f}{st(x.rf_p)} & "
                 f"{x.F:.1f} & {x.iv:.3f}{st(x.iv_p)} ({x.iv_se:.3f}) & {x.lin_pp:.2f}{st(x.akm0)} & {p3(x.akm0)} \\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / 'Robust_Clean.tex').write_text('% Generated by Customer_Tables.robust_clean_table. Do not edit by hand.\n' + '\n'.join(L) + '\n')


def timing_ppml_figure(OUT, FIG, TAB, EXP=None):
    """Figure A.1 as asked by David (Nov 24, 2026), from timing_ppml.csv: the control-function Poisson IV (Table 2) at each horizon, shown
    where the first stage is positive with F >= 10 (supplier clusters, as Table 2), 68 / 90 percent bands from the supplier bootstrap; both
    directions on one scale (FIG/timing_ppml.pdf). With EXP, also a background version with a second row, the Poisson reduced form at every
    horizon with supplier-clustered bands (EXP/timing_ppml_rf.pdf)."""
    _timing_ppml_plot(OUT, FIG, 'timing_ppml', 1, dirs=('cs',))
    if EXP is not None:
        _timing_ppml_plot(OUT, EXP, 'timing_ppml_both', 1)
        _timing_ppml_plot(OUT, EXP, 'timing_ppml_rf', 2)
    _timing_ppml_macros(OUT, TAB)


def _timing_ppml_plot(OUT, FIG, name, rows, dirs=('cs', 'sc')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = pd.read_csv(OUT / 'timing_ppml.csv').sort_values('h')
    cols = [c for c in [('cs', 'Customers\u2019 greening \u2192 supplier\n(travels upstream; h = 1 is Table 2)', BLUE),
                        ('sc', 'Suppliers\u2019 greening \u2192 customer\n(travels downstream; 1997 input shares)', ORANGE)] if c[0] in dirs]
    fig, axes = plt.subplots(rows, len(cols), figsize=(5.6 * len(cols) - 0.7, 4.2 if rows == 1 else 7.4), sharex=True, sharey='row', squeeze=False)
    for j, (dr, title, col) in enumerate(cols):
        q = d[d.direction == dr]
        h = q.h.to_numpy()
        ok = ((q.F >= FMIN) & (q.fs > 0)).to_numpy()
        series = [(q.iv.to_numpy(), q.iv_se.to_numpy(), ok), (q.rf.to_numpy(), q.rf_se.to_numpy(), np.ones(len(q), bool))][:rows]
        for i, (b, se, show) in enumerate(series):
            ax = axes[i, j]
            bb, ss = np.where(show, b, np.nan), np.where(show, se, np.nan)
            for zc, al in [(1.645, 0.16), (1.0, 0.34)]:
                ax.fill_between(h, bb - zc * ss, bb + zc * ss, color=col, alpha=al, lw=0)
            ax.plot(h, bb, color=col, lw=2)
            ax.plot(h[show], bb[show], ls='none', marker='o', ms=4.5, color=col, zorder=3)
            ax.axhline(0, color=INK2, lw=0.7)
            if dr == 'cs':
                ax.axvline(1, color=INK2, lw=0.8, ls=':')
            if i == 0:
                ax.set_title(title, fontsize=10.5, color=INK, loc='left')
            ax.grid(axis='y', color=GRID, lw=0.6)
            hmax = int(h[show].max()) if len(cols) == 1 else 20     # one panel: end the axis at the last horizon reported
            ax.set_xlim(-0.6, hmax + 0.6)
            ax.set_xticks(range(0, hmax + 1, 2))
            ax.tick_params(labelsize=8, colors=INK2)
            for s_ in ['top', 'right']:
                ax.spines[s_].set_visible(False)
            for s_ in ['left', 'bottom']:
                ax.spines[s_].set_color('#c9c8c3')
    axes[0, 0].set_ylabel('Poisson IV: log points per SD', fontsize=8.8, color=INK2)
    if rows > 1:
        axes[1, 0].set_ylabel('Poisson reduced form: log points per SD', fontsize=8.8, color=INK2)
    fig.supxlabel('horizon h: years from the end of the partners\u2019 five-year window' + ('\n' if len(cols) == 1 else ' ') + 'to the outcome year',
                  fontsize=8.8, color=INK2)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.png', dpi=170)
    fig.savefig(FIG / f'{name}.pdf')
    plt.close(fig)


def _timing_ppml_macros(OUT, TAB):
    "Macros for the text on Figure A.1 (timing_ppml.csv); also checks that h = 1 of the customer direction is Table 2's Poisson IV."
    d = pd.read_csv(OUT / 'timing_ppml.csv').sort_values('h')
    e1 = pd.read_csv(OUT / 'table_e1_coefs.csv')
    iv1 = float(e1[(e1.column == 4) & (e1.term == 'x')].coef.iloc[0])
    cs1 = d[(d.direction == 'cs') & (d.h == 1)].iloc[0]
    claim(lambda: abs(cs1.iv - iv1) < 1e-6 * max(1, abs(iv1)), f'Figure A.1 at h = 1 ({cs1.iv:.4f}) is not Table 2 column 3 ({iv1:.4f})')
    mac = {}
    for dr, K in [('cs', 'CS'), ('sc', 'SC')]:
        q = d[d.direction == dr]
        h = q.h.to_numpy()
        ok = ((q.F >= FMIN) & (q.fs > 0)).to_numpy()
        sig = [int(x) for x in q.h[ok & (q.iv_p < 0.10).to_numpy()]]
        mac.update({f'tp{K}shown': runs_text([int(x) for x in h[ok]]) if ok.any() else 'none', f'tp{K}sig': runs_text(sig) if sig else 'none',
                    f'tp{K}ivOne': f'{q[q.h == 1].iv.iloc[0]:.2f}', f'tp{K}ivOneP': p3(q[q.h == 1].iv_p.iloc[0]),
                    f'tp{K}rfOne': f'{q[q.h == 1].rf.iloc[0]:.3f}'})
        if dr == 'sc':
            claim(lambda: all(q.set_index('h').loc[s, 'iv'] < 0 for s in sig), 'supplier side: an estimate significant at 10% is not negative')
            mac['tpSCivMin'] = f'{q.iv[ok].min():.2f}'
    (TAB / 'Timing_PPML_macros.tex').write_text('% Generated by Customer_Tables.timing_ppml_figure. Do not edit by hand.\n'
                                                + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))


class Customer_Tables:
    "Tables and figure of the customer-IV draft, built from Specifications/Customer_IV/output."

    def __init__(self, P):
        self.Root = P.Directory / 'Specifications' / 'Customer_IV'
        self.Out = self.Root / 'output'
        self.Tab = P.Directory / 'Results' / 'Tables'
        self.Fig = P.Directory / 'Results' / 'Figures'
        self.Exp = self.Root / 'exploratory'                 # tables and figures that are not paper exhibits

    def Tables(self):
        """
        Build Tables E1, E3, E2 and Figure E1 from the saved outputs (each only if its outputs exist).

        Output: Results/Tables/{Customer_IV,Supplier_IV,Timing_both}.tex and *_macros.tex, Results/Figures/timing_both.pdf
        """
        self.Tab.mkdir(parents=True, exist_ok=True)
        self.Exp.mkdir(parents=True, exist_ok=True)
        if (self.Out / 'table_e1_coefs.csv').exists():
            customer_table(self.Out, self.Tab)
        if (self.Out / 'table_e3_coefs.csv').exists() and (self.Out / 'timing_both.csv').exists():
            supplier_table(self.Out, self.Tab, self.Exp)
        if (self.Out / 'timing_both.csv').exists() and (self.Out / 'timing_coverage.csv').exists():
            timing_table(self.Out, self.Tab, self.Exp)
            timing_figure(self.Out, self.Fig)
        robust_tables(self.Out, self.Tab)
        if (self.Out / 'robust_shifts.csv').exists():
            robust_shifts_table(self.Out, self.Tab)
        if (self.Out / 'timing_ppml.csv').exists() and (self.Out / 'table_e1_coefs.csv').exists():
            timing_ppml_figure(self.Out, self.Fig, self.Tab, self.Exp)
        if (self.Out / 'robust_clean.csv').exists():
            robust_clean_table(self.Out, self.Exp)
        io_timing(self.Out, self.Exp, self.Exp)
        sector_timing(self.Out, self.Exp, self.Exp)
        segment_timing(self.Out, self.Exp, self.Exp)
        if CLAIMS:
            print(f'{len(CLAIMS)} statement(s) of the draft are not supported by these numbers:'); [print('  -', c) for c in CLAIMS]

    def Check_Reproduction(self, rtol=1e-6):
        """
        Compare the saved outputs with the reference run of the draft's authors (Specifications/Customer_IV/reference/): for every
        numeric column the two files share, the largest relative deviation (absolute where the reference is near zero). Prints
        one line per file and returns the table of deviations; a column above rtol is listed.
        """
        ref = self.Root / 'reference'
        rows = []
        for f in sorted(ref.glob('*.csv')):
            new = self.Out / f.name
            if not new.exists():
                rows.append(dict(file=f.name, columns=0, worst=np.nan, above_tol=['missing output']))
                continue
            a, b = pd.read_csv(f), pd.read_csv(new)
            if len(a) != len(b):
                rows.append(dict(file=f.name, columns=0, worst=np.nan, above_tol=[f'rows {len(a)} vs {len(b)}']))
                continue
            dev = {}
            for c in a.columns.intersection(b.columns):
                if a[c].dtype.kind in 'fiu' and b[c].dtype.kind in 'fiu':
                    x, y = a[c].to_numpy(float), b[c].to_numpy(float)
                    ok = np.isfinite(x) & np.isfinite(y)
                    same_na = (np.isnan(x) == np.isnan(y)).all() and (np.isposinf(x) == np.isposinf(y)).all()
                    d = np.abs(x[ok] - y[ok]) / np.maximum(np.abs(x[ok]), 1e-3)
                    dev[c] = float(d.max()) if len(d) and same_na else (0.0 if same_na else np.inf)
            rows.append(dict(file=f.name, columns=len(dev), worst=max(dev.values()) if dev else 0.0,
                             above_tol=[c for c, v in dev.items() if v > rtol]))
        out = pd.DataFrame(rows)
        for r in out.itertuples():
            print(f"{r.file:28s} {r.columns:3d} numeric columns, largest relative deviation {r.worst:.2e}" +
                  (f"; above {rtol:g}: {', '.join(r.above_tol)}" if r.above_tol else ''))
        return out
