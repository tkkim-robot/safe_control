"""Rates with 95 % Wilson intervals, paired tests and the pass criterion for the CSV of dpcbf_bench.py."""
import argparse
import collections
import csv

import numpy as np
from scipy.stats import binomtest

# Fig. 8 of the paper: success and infeasible rate, percent
PAPER = {
    'dpcbf': {1: (100, 0), 10: (100, 0), 30: (86.3, 9.3), 50: (70.3, 19.3), 100: (32.3, 51.3)},
    'c3bf': {1: (100, 0), 10: (79.7, 8.0), 30: (39.0, 36.7), 50: (16.0, 64.0), 100: (0.7, 92.3)},
    'ma_vo': {1: (100, 0), 10: (78.3, 8.3), 30: (36.3, 40.7), 50: (21.3, 63.0), 100: (6.5, 84.0)},
    'dzone': {1: (98.3, 1.7), 10: (69.7, 30.3), 30: (14.7, 84.7), 50: (3.0, 96.7), 100: (0.0, 99.7)},
}


def wilson(k, n, z=1.96):
    p, den = k / n, 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return 100 * (mid - half), 100 * (mid + half)


def verdict(name, good, text):
    print(f'[bench] {name} {"PASS" if good else "FAIL"} {text}')
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+')
    parser.add_argument('--by-radius', action='store_true')
    parser.add_argument('--criterion', action='store_true')
    args = parser.parse_args()
    data = collections.defaultdict(dict)
    for name in args.files:
        with open(name, encoding='ascii') as handle:
            for row in csv.DictReader(handle):
                data[row['method'], int(row['n'])][float(row['rmax']), int(row['trial'])] = row
    rate = {}
    print('method          N  runs  success [95 % CI]      paper  infeas.  paper  collis.  timeout  '
          'QP cost median   mean  time   hidden  grazing')
    for (method, n), runs in data.items():
        groups = [('', runs)]
        if args.by_radius:
            groups += [(f' r<={r}', {k: v for k, v in runs.items() if k[0] == r}) for r in (0.3, 0.5, 0.7)]
        for tag, part in groups:
            count = collections.Counter(v['outcome'] for v in part.values())
            total = len(part)
            done = [v for v in part.values() if v['outcome'] == 'success']
            cost = [float(v['cost']) for v in done]
            low, high = wilson(count['success'], total)
            ref = PAPER.get(method, {}).get(n, ('-', '-'))
            if count['solver_failure']:
                print(f'  {count["solver_failure"]} solver failures')
            pct = {k: 100 * count[k] / total for k in ('success', 'infeasible', 'collision', 'timeout')}
            if not tag:
                rate[method, n] = pct
            # hidden: successes that touch an obstacle between two time steps
            hidden = sum(float(v['clearance']) < 0 for v in done)
            # grazing: collisions with an overlap of less than 1 mm
            grazing = sum(v['outcome'] == 'collision' and float(v['clearance']) > -1e-3 for v in part.values())
            med, mean, dur = ((np.median(cost), np.mean(cost), np.mean([float(v['time']) for v in done]))
                              if done else (np.nan,) * 3)
            print(f'{method:13s} {n:3d} {total:5d}  {pct["success"]:5.1f} [{low:5.1f}, {high:5.1f}] '
                  f'{ref[0]:>8}  {pct["infeasible"]:6.1f} {ref[1]:>6}  {pct["collision"]:6.1f}  '
                  f'{pct["timeout"]:6.1f}  {med:12.3g} {mean:8.3g} {dur:5.1f}  {hidden:4d}     {grazing:4d}{tag}')
    numbers = sorted({n for _, n in data})
    pvalue = {}
    for first, second in (('dpcbf', 'c3bf'), ('dpcbf_era', 'c3bf_era'), ('dpcbf', 'c3bf_buffer'),
                          ('dpcbf', 'ma_vo'), ('dpcbf', 'dzone')):
        for n in numbers:
            one, two = data.get((first, n)), data.get((second, n))
            if not one or not two:
                continue
            pairs = [(one[k]['outcome'] == 'success', two[k]['outcome'] == 'success') for k in one if k in two]
            wins, losses = sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)
            pvalue[first, second, n] = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
            print(f'paired {first} / {second} N={n}: only first succeeds {wins}, only second {losses}, '
                  f'McNemar p = {pvalue[first, second, n]:.2g}')
    if args.criterion:
        ok = []
        for name, method in (('C3', 'dpcbf'), ('C4', 'c3bf')):
            diff = {n: rate[method, n]['success'] - PAPER[method][n][0] for n in numbers}
            ok.append(verdict(name, max(map(abs, diff.values())) <= 10, f'{method} success minus paper: '
                              + ', '.join(f'N={n}: {d:+.1f}' for n, d in diff.items())))
        many = [n for n in numbers if n >= 10]
        ok.append(verdict('C5', all(
            rate['dpcbf', n]['success'] > rate['c3bf', n]['success']
            and rate['dpcbf', n]['infeasible'] < rate['c3bf', n]['infeasible']
            and pvalue['dpcbf', 'c3bf', n] < 0.01 for n in many),
            'DPCBF more successes and fewer infeasible runs than C3BF, N = ' + ', '.join(map(str, many))))

        def median(method, n):
            return np.median([float(v['cost']) for v in data[method, n].values() if v['outcome'] == 'success'] or [np.nan])
        few = [n for n in many if n < 100]
        ok.append(verdict('C6', all(median('dpcbf', n) < median('c3bf', n) for n in few),
                          'median QP cost of successes, DPCBF / C3BF: '
                          + ', '.join(f'N={n}: {median("dpcbf", n):.3g} / {median("c3bf", n):.3g}' for n in few)))
        print(f'[bench] all: {"PASS" if all(ok) else "FAIL"}')


if __name__ == '__main__':
    main()
