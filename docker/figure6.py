"""The scene of Fig. 6: a robot inside a ring of ten closing obstacles."""
import argparse

import numpy as np

import dpcbf_bench as bench

# Speeds of the drawn arrows, read from the PDF, counter-clockwise from the obstacle in front.
ARROWS = [0.499, 0.961, 0.786, 0.679, 0.325, 0.325, 0.246, 0.893, 0.681, 0.766]


def ring(factor):
    angle = np.arange(10) * np.pi / 5
    speed = factor * np.array(ARROWS)
    return np.column_stack([11 + 5.5 * np.cos(angle), 7.5 + 5.5 * np.sin(angle), np.full(10, 0.7),
                            -speed * np.cos(angle), -speed * np.sin(angle)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', default='dpcbf,c3bf,dpcbf_era,c3bf_era,dpcbf_default,'
                                             'dpcbf_printed,ma_vo,dzone')
    result = {}
    for method in parser.parse_args().methods.split(','):
        for factor, name in ((0.5, 'displacement speed'), (1.0, 'arrow speed')):
            out = bench.simulate(method, ring(factor), x0=[9, 7.5, 0, 0.5], goal=[20, 7.5, 0],
                                 walls=None, t_max=40)
            result[method, factor] = out
            print(f'  {method:14s} {name:19s} {out[0]:10s} t = {out[1]:5.2f} s, '
                  f'QP cost {out[2]:8.3f}, clearance {out[3]:6.3f} m')
    ours, cone = result['dpcbf', 0.5], result['c3bf', 0.5]
    good = (ours[0] == 'success' and abs(ours[1] - 7.9) <= 0.2 * 7.9
            and cone[0] == 'infeasible' and cone[1] < 1.5 * bench.DT)
    print(f'[fig6] C2 {"PASS" if good else "FAIL"} (paper: DPCBF at the goal at 7.9 s, C3BF infeasible)')


if __name__ == '__main__':
    main()
