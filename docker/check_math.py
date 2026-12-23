"""Compares the barriers of the repository with the equations of the paper."""
import argparse
import math

import cvxpy as cp
import numpy as np

import dpcbf_bench as bench
from safe_control.dynamic_env.kinematic_bicycle2D_c3bf import KinematicBicycle2D_C3BF
from safe_control.dynamic_env.kinematic_bicycle2D_dpcbf import KinematicBicycle2D_DPCBF

RADIUS = 0.3


def paper_dpcbf(state, obs, k_lambda, k_mu, s=1.05):
    """Eq. (13)-(15); gains of issue 40, scaled with the radius of the obstacle."""
    r = (obs[2] + RADIUS) * s
    scale = math.sqrt(s**2 - 1) / r
    p = obs[:2] - state[:2]
    v = obs[3:5] - state[3] * np.array([math.cos(state[2]), math.sin(state[2])])
    along = p / np.linalg.norm(p)
    vx, vy = v @ along, v @ np.array([-along[1], along[0]])
    d = math.sqrt(p @ p - r**2)
    return vx + scale * k_lambda * d / np.linalg.norm(v) * vy**2 + scale * k_mu * d


def lateral_term(state, obs, k_lambda, s=1.05):
    """Twice the last term of dh/dv, whose sign was wrong in 14ac06f: adds it with the sign changed."""
    r = (obs[2] + RADIUS) * s
    p = obs[:2] - state[:2]
    v = obs[3:5] - state[3] * np.array([math.cos(state[2]), math.sin(state[2])])
    los = math.atan2(p[1], p[0])
    vy = -math.sin(los) * v[0] + math.cos(los) * v[1]
    gain = 2 * k_lambda * math.sqrt(s**2 - 1) / r * math.sqrt(p @ p - r**2)
    return 2 * gain * vy * math.sin(los - state[2]) / np.linalg.norm(v)


def paper_c3bf(state, obs):
    r = obs[2] + RADIUS
    p = obs[:2] - state[:2]
    v = obs[3:5] - state[3] * np.array([math.cos(state[2]), math.sin(state[2])])
    return p @ v + math.sqrt(p @ p - r**2) * np.linalg.norm(v)


def difference(func, x, eps=1e-6):
    return np.array([(func(x + eps * e) - func(x - eps * e)) / (2 * eps) for e in np.eye(len(x))])


def rel(a, b):
    return float(np.linalg.norm(np.subtract(a, b)) / max(1.0, np.linalg.norm(b)))


def samples(count, rng):
    while count:
        state = np.array([0, 0, rng.uniform(-3, 3), rng.uniform(0.2, 3.5)])
        obs = np.array([*rng.uniform(-10, 10, 2), rng.uniform(0.1, 0.7), *rng.uniform(-0.8, 0.8, 2)])
        if np.linalg.norm(obs[:2]) > 1.05 * (obs[2] + RADIUS) + 0.1:
            count -= 1
            yield state, obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=2000)
    count = parser.parse_args().samples
    rng = np.random.default_rng(1)
    gains = bench.AUTHOR_GAINS
    exact = KinematicBicycle2D_DPCBF(0.05, {'radius': RADIUS, 'eps_d': 1e-9, 'eps_v': 1e-9, **gains})
    model = KinematicBicycle2D_DPCBF(0.05, {'radius': RADIUS, **gains})
    cone = KinematicBicycle2D_C3BF(0.05, {'radius': RADIUS})
    err = {k: [] for k in ('dpcbf h, smoothing off', 'dpcbf h, smoothing on', 'dpcbf gradient',
                           'c3bf h', 'c3bf gradient', 'dpcbf h_dot with obstacle motion',
                           'dpcbf h_dot without obstacle motion (paper eq. 22)',
                           '14ac06f gradient', '14ac06f gradient, sign of last term of dh/dv')}
    for state, obs in samples(count, rng):
        col = state.reshape(4, 1)
        truth = paper_dpcbf(state, obs, **gains)
        h, grad = model.agent_barrier(col, obs, RADIUS)
        err['dpcbf h, smoothing off'].append(rel(exact.agent_barrier(col, obs, RADIUS)[0], truth))
        err['dpcbf h, smoothing on'].append(rel(h, truth))
        err['dpcbf gradient'].append(rel(grad[0], difference(
            lambda x, o=obs: model.agent_barrier(x.reshape(4, 1), o, RADIUS)[0], state)))
        hc, gc = cone.agent_barrier(col, obs, RADIUS)
        err['c3bf h'].append(rel(hc, paper_c3bf(state, obs)))
        err['c3bf gradient'].append(rel(gc[0], difference(lambda x, o=obs: paper_c3bf(x, o), state)))
        u = np.array([[rng.uniform(-5, 5)], [rng.uniform(-0.28, 0.28)]])
        rate = (model.f(col) + model.g(col) @ u)[:, 0]

        def along(t, x=state, o=obs, dx=rate):
            moved = o + t * np.array([o[3], o[4], 0, 0, 0])
            return model.agent_barrier((x + t * dx).reshape(4, 1), moved, RADIUS)[0]
        h_dot = (along(1e-6) - along(-1e-6)) / 2e-6
        no_drift = float(grad[0] @ rate)
        err['dpcbf h_dot with obstacle motion'].append(rel(no_drift - grad[0, :2] @ obs[3:5], h_dot))
        err['dpcbf h_dot without obstacle motion (paper eq. 22)'].append(rel(no_drift, h_dot))
        _, old = bench.era_barrier(model, col, obs)
        numeric = difference(lambda x, o=obs: paper_dpcbf(x, o, **gains), state)
        err['14ac06f gradient'].append(rel(old[0], numeric))
        fixed = old[0].copy()
        fixed[3] += lateral_term(state, obs, gains['k_lambda'])
        err['14ac06f gradient, sign of last term of dh/dv'].append(rel(fixed, numeric))
    print(f'{count} random states; relative error      median        max')
    for key, val in err.items():
        print(f'  {key:52s} {np.median(val):9.2e} {np.max(val):9.2e}')
    checked = [k for k in err if k in ('dpcbf h, smoothing off', 'dpcbf gradient', 'c3bf h',
                                       'c3bf gradient', 'dpcbf h_dot with obstacle motion')]
    good = all(np.max(err[k]) < 1e-4 for k in checked)

    # Clarabel called directly against Clarabel through cvxpy, on random CBF-QPs
    worst, clash, infeasible = 0.0, 0, 0
    lim = np.array([5.0, 0.28])
    for _ in range(300):
        n = int(rng.integers(1, 12))
        a, b = rng.normal(size=(n, 2)) * [1, 5], rng.normal(size=n) + 0.8
        ref = rng.uniform(-lim, lim)
        rows, box = bench.box_rows(*lim)
        x, status = bench.solve_qp(2 * np.eye(2), -2 * ref, np.vstack([-a, rows]),
                                   np.concatenate([b, box]))
        var = cp.Variable(2)
        problem = cp.Problem(cp.Minimize(cp.sum_squares(var - ref)), [a @ var + b >= 0, cp.abs(var) <= lim])
        problem.solve(solver=cp.OSQP, eps_abs=1e-9, eps_rel=1e-9, max_iter=200000)
        clash += (status == 'optimal') != (problem.status == 'optimal')
        infeasible += status != 'optimal'
        if status == 'optimal' and problem.status == 'optimal':
            worst = max(worst, float(np.abs(x - var.value).max()))
    print(f'QP: Clarabel against OSQP on 300 random problems ({infeasible} infeasible): '
          f'{clash} different verdicts, largest difference {worst:.1e}')
    print(f'[math] C1 {"PASS" if good else "FAIL"}')


if __name__ == '__main__':
    main()
