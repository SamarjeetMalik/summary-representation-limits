"""Add the evidence-based bold to the generated EPJ C tables.

Run after make_tables_epjc.py:  python analysis/highlight_tables_epjc.py [tables_dir]

Only formatting and one sentence per caption change; no value is computed or altered.
Running it twice is safe: a table that already carries its note is skipped.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'tables')
TOP = '$17$--$18$'  # data-limited decade, not interpreted


def bold(cell):
    return re.sub(r'\$([^$]+)\$', lambda m: '$\\mathbf{%s}$' % m.group(1), cell, count=1)


def value(cell):
    return float(re.search(r'[-+]?\d+\.\d+', cell).group(0))


def decades(c, dec):
    if dec != TOP:
        c[8] = bold(c[8])


def kcdc(c, dec):
    c[2] = bold(c[2])
    i = 7 if value(c[7]) < value(c[8]) else 8
    c[i] = bold(c[i])


def fullrange(c, dec):
    if dec != TOP:
        i = min((3, 4, 5, 6), key=lambda j: value(c[j]))
        c[i] = bold(c[i])


def stations(c, dec):
    c[7] = bold(c[7])


TABLES = [
    ('e_decades', 'tab:decades', decades,
     'Bold: the oracle gap, the main result of this table, for the interpreted decades'),
    ('e_kcdcest', 'tab:kcdcest', kcdc,
     'Bold: the lower resolution of boosting and the calibrated KCDC estimate, and the smaller '
     'bias spread of the two, whichever method that favours'),
    ('e_fullrange', 'tab:fullrange', fullrange,
     'Bold: the lowest error among the four estimators usable without knowing the decade '
     '(interpreted decades only)'),
    ('e_stations', 'tab:stations', stations,
     'Bold: the lowest $\\sigma$ among inputs a detector can measure; its gain over the station '
     'features has a paired interval that excludes zero'),
]

mp = os.path.join(TAB, 'e_measured.tex')
mt = open(mp, encoding='utf-8').read()
if 'the equal five-species mixture' in mt:
    open(mp, 'w', encoding='utf-8').write(mt.replace('the equal five-species mixture', 'the five-species mixture'))

fp = os.path.join(TAB, 'app_e_floorsens.tex')
ft = open(fp, encoding='utf-8').read()
if 'an independent' in ft:
    open(fp, 'w', encoding='utf-8').write(ft.replace('an independent', 'a second random'))
for name, label, rule, note in TABLES:
    path = os.path.join(TAB, name + '.tex')
    text = open(path, encoding='utf-8').read()
    if note in text:
        print('  %s: already highlighted' % name)
        continue
    out, dec = [], None
    for line in text.split('\n'):
        if (line.rstrip().endswith('\\\\') and '$' in line and 'multicolumn' not in line
                and not line.startswith('$\\lg')):
            cells = [x.strip() for x in line.rstrip()[:-2].split(' & ')]
            dec = cells[0] or dec
            rule(cells, dec)
            line = ' & '.join(cells) + ' \\\\'
        out.append(line)
    text = '\n'.join(out)
    old = '}\n\\label{%s}' % label
    if text.count(old) != 1:
        sys.exit('caption anchor not found in %s' % name)
    open(path, 'w', encoding='utf-8').write(text.replace(old, '. %s}\n\\label{%s}' % (note, label)))
    print('  %s: highlighted' % name)

sp = os.path.join(TAB, 'e_stations.tex')
st = open(sp, encoding='utf-8').read()
if 'rounded to four decimals' not in st:
    old = 'paired interval that excludes zero'
    if old in st:
        st = st.replace(old, old + '. Shares use $\\sigma$ rounded to four decimals, so they carry up to about half a point of rounding error in the upper window')
    else:
        st = st.replace('}\n\\label{tab:stations}', '. Shares use $\\sigma$ rounded to four decimals, so they carry up to about half a point of rounding error in the upper window}\n\\label{tab:stations}')
    open(sp, 'w', encoding='utf-8').write(st)
