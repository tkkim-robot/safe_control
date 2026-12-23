"""Benchmark of "Beyond Collision Cones" (DPCBF, ICRA 2026) with the classes of this repository.

The authors' benchmark script is not public. This one is ours: the scenes are
reconstructed from the figures of the paper (see make_scene), while the robot
model, the nominal controller, the tracking loop, the barriers C3BF and DPCBF
and the CBF-QP matrices come from the repository, unchanged.

Not from the repository, written here from the papers:
  * the baselines "ma_vo" (MA-CBF-VO) and "dzone" (dynamic zone-based CBF);
  * DirectQP, which gives the matrices of CBFQP to Clarabel instead of Gurobi.
"""
import argparse
import contextlib
import csv
import math
import multiprocessing
import os
import time

import clarabel
import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog

from safe_control.dynamic_env.main import LocalTrackingControllerDyn
from safe_control.dynamic_env.robot import BaseRobotDyn
from safe_control.position_control.cbf_qp import CBFQP
from safe_control.utils import env

DT = 0.05
T_MAX = 100.0
Y_WALLS = (0.0, 30.0)
START = np.array([3.0, 15.0, 0.0, 1.0])
GOAL = np.array([50.0, 15.0, 0.0])
AUTHOR_GAINS = {'k_lambda': 0.6, 'k_mu': 1.5}  # parkcart1595 in issue 40

METHODS = {
    'dpcbf': {'model': 'KinematicBicycle2D_DPCBF', **AUTHOR_GAINS},
    'c3bf': {'model': 'KinematicBicycle2D_C3BF'},
    # state of the code at the time of submission (barrier of 14ac06f, no obstacle drift)
    'dpcbf_era': {'model': 'KinematicBicycle2D_DPCBF', 'era': True, **AUTHOR_GAINS},
    'c3bf_era': {'model': 'KinematicBicycle2D_C3BF', 'era': True},
    # ten nearest obstacles, the default of the repository
    'dpcbf_near10': {'model': 'KinematicBicycle2D_DPCBF', 'near': 10, **AUTHOR_GAINS},
    'c3bf_near10': {'model': 'KinematicBicycle2D_C3BF', 'near': 10},
    # C3BF with the same 5 % safety buffer as DPCBF (the class has none)
    'c3bf_buffer': {'model': 'KinematicBicycle2D_C3BF', 'buffer': 1.05},
    # other gains
    'dpcbf_default': {'model': 'KinematicBicycle2D_DPCBF'},
    'dpcbf_printed': {'model': 'KinematicBicycle2D_DPCBF', 'constant_gains': (0.144, 0.505)},
    # baselines written from their papers
    'ma_vo': {'model': 'KinematicBicycle2D_C3BF', 'own': 'ma_vo'},
    'ma_vo_slow': {'model': 'KinematicBicycle2D_C3BF', 'own': 'ma_vo', 'own_alpha': 1.5},
    'dzone': {'model': 'KinematicBicycle2D_C3BF', 'own': 'dzone'},
}


def solve_qp(hess, lin, a_in, b_in):
    """min 0.5 x'Hx + lin'x  s.t.  a_in x <= b_in. Returns (x, status).

    Clarabel solves the problem with normalised rows. It sometimes stops at its iteration limit
    although the problem is easy, so only two answers are taken as they are: "Solved", and
    "PrimalInfeasible" if the linear program for the largest slack (HiGHS) agrees. Otherwise the
    linear program decides about feasibility and OSQP computes the solution.
    """
    norm = np.maximum(np.linalg.norm(a_in, axis=1), 1e-9)
    a_in, b_in = a_in / norm[:, None], b_in / norm
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solution = clarabel.DefaultSolver(
        sparse.csc_matrix(np.triu(hess)), lin, sparse.csc_matrix(a_in), b_in,
        [clarabel.NonnegativeConeT(len(b_in))], settings).solve()
    if solution.status == clarabel.SolverStatus.Solved:
        return np.array(solution.x), 'optimal'
    size = len(lin)
    best = linprog(np.append(np.zeros(size), -1.0), A_ub=np.column_stack([a_in, np.ones(len(b_in))]),
                   b_ub=b_in, bounds=[(None, None)] * size + [(None, 1.0)])
    if best.status == 0 and -best.fun < -1e-9:
        return None, 'infeasible'
    solver = osqp.OSQP()
    solver.setup(sparse.csc_matrix(np.triu(hess)), lin, sparse.csc_matrix(a_in),
                 np.full(len(b_in), -np.inf), b_in, verbose=False, eps_abs=1e-8, eps_rel=1e-8,
                 max_iter=200000)
    result = solver.solve()
    if result.info.status == 'solved':
        return result.x, 'optimal'
    # feasible but not solved: the point with the largest slack, reported as such
    return best.x[:size], 'solver_failure'


def box_rows(a_max, beta_max):
    rows = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    return rows, np.array([a_max, a_max, beta_max, beta_max])


class DirectQP:
    """Stands in for the cvxpy problem of CBFQP: same matrices, Clarabel instead of Gurobi."""

    def __init__(self, controller):
        self.ctl = controller
        self.status = None

    def solve(self, **_ignored):
        ctl = self.ctl
        a_cbf, b_cbf = ctl.A1.value, ctl.b1.value[:, 0]
        used = np.any(a_cbf != 0, axis=1) | (b_cbf != 0)
        rows, lim = box_rows(ctl.robot_spec['a_max'], ctl.robot_spec['beta_max'])
        x, self.status = solve_qp(2 * np.eye(2), -2 * ctl.u_ref.value[:, 0],
                                  np.vstack([-a_cbf[used], rows]),
                                  np.concatenate([b_cbf[used], lim]))
        ctl.u.value = None if x is None else x.reshape(2, 1)


def era_barrier(robot, state, obs, scale=1.05):
    """DPCBF and gradient as in robots/kinematic_bicycle2D_dpcbf.py at 14ac06f (2025-09-13)."""
    theta, v = state[2, 0], state[3, 0]
    ovx, ovy = obs[3], obs[4]
    ego = (obs[2] + robot.robot_spec['radius']) * scale
    px, py = obs[0] - state[0, 0], obs[1] - state[1, 0]
    vrx, vry = ovx - v * np.cos(theta), ovy - v * np.sin(theta)
    p, w = np.hypot(px, py), np.hypot(vrx, vry)
    rot = np.arctan2(py, px)
    nx = np.cos(rot) * vrx + np.sin(rot) * vry
    ny = -np.sin(rot) * vrx + np.cos(rot) * vry
    d = np.sqrt(max(p**2 - ego**2, 1e-6))
    adapt = np.sqrt(scale**2 - 1) / ego
    kl, km = robot.k_lambda * adapt, robot.k_mu * adapt
    h = nx + kl * d / w * ny**2 + km * d
    grad = np.zeros((1, 4))
    grad[0, 0] = (py * ny / p**2 - kl * px * ny**2 / w / d
                  - 2 * kl * d / w * ny * py / p**2 * nx - km * px / d)
    grad[0, 1] = (-px * ny / p**2 - kl * py * ny**2 / w / d
                  + 2 * kl * d / w * ny * px / p**2 * nx - km * py / d)
    grad[0, 2] = (-v * np.sin(rot - theta)
                  - kl * d * v * (ovx * np.sin(theta) - ovy * np.cos(theta)) * ny**2 / w**3
                  - 2 * kl * d * ny * v * np.cos(rot - theta) / w)
    grad[0, 3] = (-np.cos(rot - theta)
                  - kl * d / w**3 * (v - ovx * np.cos(theta) - ovy * np.sin(theta)) * ny**2
                  - 2 * kl * d * ny * np.sin(rot - theta) / w)
    return h, grad


class EraCBFQP(CBFQP):
    """CBF rows as before 27d8569: L_f h + alpha h, without the motion of the obstacle."""

    def solve_control_problem(self, robot_state, control_ref, obs_list):
        self.A1.value[:] = 0
        self.b1.value[:] = 0
        for i, obs in enumerate([] if obs_list is None else obs_list):
            if self.robot_spec['model'] == 'KinematicBicycle2D_DPCBF':
                h, grad = era_barrier(self.robot.robot, robot_state, obs)
            else:
                h, grad = self.robot.agent_barrier(obs)
            self.A1.value[i, :] = grad @ self.robot.g()
            self.b1.value[i, :] = grad @ self.robot.f() + self.cbf_param['alpha'] * h
        self.u_ref.value = control_ref['u_ref']
        self.cbf_controller.solve()
        self.status = self.cbf_controller.status
        return self.u.value


# ---- baselines written from their papers ------------------------------------------------

def relative(state, obs):
    """Relative position and velocity (obstacle minus robot); arrays over the obstacles."""
    p = obs[:, :2] - state[:2]
    v = obs[:, 3:5] - state[3] * np.array([np.cos(state[2]), np.sin(state[2])])
    return p, v


def h_cone(state, obs, r):
    p, v = relative(state, obs)
    d2 = np.maximum((p**2).sum(1) - r**2, 1e-6)
    return (p * v).sum(1) + np.sqrt(d2) * np.linalg.norm(v, axis=1)


def h_braking(state, obs, r, u_max):
    """MA-CBF-VO, eq. (28)-(29): distance minus braking distance."""
    p, v = relative(state, obs)
    dist = np.linalg.norm(p, axis=1)
    closing = np.minimum(0.0, (p * v).sum(1) / dist)
    return dist - r - closing**2 / (2 * u_max)


def h_zone(state, obs, r, sharp=10.0):
    """Dynamic zone, eq. (22) of the CVaR barrier paper, with softplus for max(0, .)."""
    p, v = relative(state, obs)
    cosine = (p * v).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
    delta = np.logaddexp(0.0, -sharp * cosine) / sharp
    return (p**2).sum(1) - (r * (1 + delta))**2


def cbf_rows(func, state, obs, f, g, alpha):
    """Rows a, b of a'u + b >= 0 for h_dot + alpha h >= 0; gradient by central differences."""
    eps = 1e-6
    grad = np.zeros((len(obs), 4))
    for k in range(4):
        step = np.zeros(4)
        step[k] = eps
        grad[:, k] = (func(state + step, obs) - func(state - step, obs)) / (2 * eps)
    drift = -(grad[:, :2] * obs[:, 3:5]).sum(1)  # dh/dp_obs = -dh/dp_robot
    return grad @ g, grad @ f + drift + alpha * func(state, obs)


class OwnBaseline:
    def __init__(self, robot, spec, kind, alpha=None, margin=1.05):
        self.robot, self.spec, self.kind, self.margin = robot, spec, kind, margin
        # 1.5 as for all barriers of the repository; 10 is the published value of MA-CBF-VO
        self.alpha = alpha or {'dzone': 1.5, 'ma_vo': 10.0}[kind]
        self.status = 'optimal'

    def solve_control_problem(self, robot_state, control_ref, obs_list):
        uref = control_ref['u_ref'][:, 0]
        self.status = 'optimal'
        if obs_list is None:
            return control_ref['u_ref']
        state = robot_state[:, 0]
        r = (obs_list[:, 2] + self.spec['radius']) * self.margin
        f, g = self.robot.f()[:, 0], self.robot.g()
        rows, lim = box_rows(self.spec['a_max'], self.spec['beta_max'])
        if self.kind == 'dzone':
            a, b = cbf_rows(lambda s, o: h_zone(s, o, r), state, obs_list, f, g, self.alpha)
            x, self.status = solve_qp(2 * np.eye(2), -2 * uref, np.vstack([-a, rows]),
                                      np.concatenate([b, lim]))
        else:
            # k_u = k_vo = 1, the published "car" values of MA-CBF-VO
            a, b = cbf_rows(lambda s, o: h_braking(s, o, r, self.spec['a_max']),
                            state, obs_list, f, g, self.alpha)
            p, v = relative(state, obs_list)
            pv, v2 = (p * v).sum(1), (v**2).sum(1) + 1e-12
            disc = pv**2 - v2 * ((p**2).sum(1) - r**2)
            hit = (disc > 0) & (pv < 0)
            tcol = np.maximum((-pv[hit] - np.sqrt(disc[hit])) / v2[hit], 1e-2)
            n = int(hit.sum())
            avo, bvo = cbf_rows(lambda s, o: h_cone(s, o, r[hit]), state, obs_list[hit], f, g,
                                self.alpha)
            hess = 2 * np.diag(np.concatenate([[1.0, 1.0], 1.0 / tcol]))
            ineq = np.vstack([np.hstack([-a, np.zeros((len(a), n))]),
                              np.hstack([-avo, np.eye(n)]),
                              np.hstack([rows, np.zeros((4, n))])])
            x, self.status = solve_qp(hess, np.concatenate([-2 * uref, np.zeros(n)]), ineq,
                                      np.concatenate([b, bvo, lim]))
        return None if x is None else x[:2].reshape(2, 1)


# ---- simulation --------------------------------------------------------------------------

class QuietRobot(BaseRobotDyn):
    def draw_collision_cone(self, *_args):
        return None

    def draw_collision_parabola(self, *_args):
        return None


class Simulation(LocalTrackingControllerDyn):
    """The repository's tracking loop with a sensing range and walls for the obstacles."""

    def __init__(self, x0, method, obstacles, walls=Y_WALLS, sensing=15.0):
        cfg = dict(METHODS[method])
        era, near = cfg.pop('era', False), cfg.pop('near', None)
        own, constant = cfg.pop('own', None), cfg.pop('constant_gains', None)
        buffer, own_alpha = cfg.pop('buffer', None), cfg.pop('own_alpha', None)
        spec = {'a_max': 5.0, 'radius': 0.3, 'beta_max': 0.28, **cfg}
        spec['num_constraints'] = near or len(obstacles)
        self.walls, self.sensing, self.constant = walls, sensing, constant
        self.collided = False
        super().__init__(x0, spec, controller_type={'pos': 'cbf_qp'}, dt=DT, env=env.Env())
        if own:
            self.pos_controller = OwnBaseline(self.robot, spec, own, own_alpha)
        else:
            kind = EraCBFQP if era else CBFQP
            self.pos_controller = kind(self.robot, spec, num_obs=self.num_constraints)
            self.pos_controller.cbf_controller = DirectQP(self.pos_controller)
        if constant:
            self.use_constant_gains(*constant)
        if buffer:
            barrier = self.robot.robot.agent_barrier
            self.robot.robot.agent_barrier = lambda x, obs, radius: barrier(x, obs, radius, beta=buffer)
        self.obs = np.array(obstacles, dtype=float)
        self.reference = None
        solve = self.pos_controller.solve_control_problem

        def solve_and_note(robot_state, control_ref, obs_list):
            self.reference = control_ref['u_ref']
            return solve(robot_state, control_ref, obs_list)
        self.pos_controller.solve_control_problem = solve_and_note

    def use_constant_gains(self, k_lambda, k_mu):
        """Gains as printed in the paper: cancel the radius-dependent factor of the class."""
        model = self.robot.robot
        barrier = model.agent_barrier

        def agent_barrier(state, obs, robot_radius):
            s = model.safety_scale
            factor = (obs[2] + robot_radius) * s / math.sqrt(s**2 - 1)
            model.k_lambda, model.k_mu = k_lambda * factor, k_mu * factor
            return barrier(state, obs, robot_radius)
        model.agent_barrier = agent_barrier

    def setup_robot(self, X0):
        self.robot = QuietRobot(X0.reshape(-1, 1), self.robot_spec, self.dt, self.ax)

    def step_dyn_obs(self):
        super().step_dyn_obs()
        if self.walls:
            low, high = self.obs[:, 1] < self.walls[0], self.obs[:, 1] > self.walls[1]
            self.obs[low, 4] = np.abs(self.obs[low, 4])
            self.obs[high, 4] = -np.abs(self.obs[high, 4])

    def get_nearest_unpassed_obs(self, detected_obs, angle_unpassed=None, obs_num=5):
        dist = np.linalg.norm(self.obs[:, :2] - self.robot.get_position(), axis=1)
        order = np.argsort(dist)[:obs_num]
        order = order[dist[order] <= self.sensing]
        return self.obs[order] if len(order) else None

    def is_collide_unknown(self):
        dist = np.linalg.norm(self.obs[:, :2] - self.robot.get_position(), axis=1)
        self.collided = bool(np.any(dist < self.obs[:, 2] + self.robot.robot_radius))
        return self.collided


def make_scene(n_obs, r_max, trial):
    rng = np.random.default_rng([42, n_obs, round(10 * r_max), trial])
    return np.column_stack([rng.uniform(8, 45, n_obs), rng.uniform(*Y_WALLS, n_obs),
                            rng.uniform(0.1, r_max, n_obs), rng.uniform(-0.8, 0.8, n_obs),
                            rng.uniform(-0.8, 0.8, n_obs)])


def simulate(method, obstacles, x0=START, goal=GOAL, walls=Y_WALLS, t_max=T_MAX):
    """Returns outcome, simulated time, QP cost, smallest clearance between two steps, path."""
    with open(os.devnull, 'w', encoding='ascii') as null, contextlib.redirect_stdout(null):
        sim = Simulation(np.array(x0, dtype=float), method, obstacles, walls)
        sim.set_waypoints(np.array([x0[:3], goal], dtype=float))
        cost, clearance, outcome, path = 0.0, np.inf, 'timeout', [sim.robot.X[:, 0].copy()]
        for step in range(int(t_max / DT)):
            rel0 = sim.obs[:, :2] - sim.robot.get_position()
            ret = sim.control_step()
            if ret == -2 and not sim.collided:
                outcome = sim.pos_controller.status
                break
            move = sim.obs[:, :2] - sim.robot.get_position() - rel0
            frac = np.clip(-(rel0 * move).sum(1) / ((move**2).sum(1) + 1e-12), 0, 1)
            gap = np.linalg.norm(rel0 + frac[:, None] * move, axis=1) - sim.obs[:, 2] - 0.3
            clearance = min(clearance, float(gap.min()))
            if ret == -2:
                outcome = 'collision'
                break
            cost += float(((sim.u_pos - sim.reference)**2).sum())
            path.append(sim.robot.X[:, 0].copy())
            if ret == -1:
                outcome = 'success'
                break
    return outcome, (step + 1) * DT, cost, clearance, np.array(path)


def job(args):
    method, n_obs, r_max, trial = args
    outcome, duration, cost, clearance, _ = simulate(method, make_scene(n_obs, r_max, trial))
    return [method, n_obs, r_max, trial, outcome, round(duration, 2), f'{cost:.6g}',
            f'{clearance:.3e}']


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--methods', default='dpcbf,c3bf')
    parser.add_argument('--numbers', default='1,10,30,50,100')
    parser.add_argument('--trials', type=int, default=100, help='per number and radius')
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    jobs = [(m, int(n), r, t) for m in args.methods.split(',') for n in args.numbers.split(',')
            for r in (0.3, 0.5, 0.7) for t in range(args.trials)]
    begin = time.time()
    with multiprocessing.Pool(args.jobs) as pool, open(args.out, 'w', newline='',
                                                       encoding='ascii') as handle:
        writer = csv.writer(handle)
        writer.writerow('method,n,rmax,trial,outcome,time,cost,clearance'.split(','))
        for row in pool.imap(job, jobs, chunksize=4):
            writer.writerow(row)
            handle.flush()
    print(f'{len(jobs)} trials in {time.time() - begin:.0f} s -> {args.out}')


if __name__ == '__main__':
    main()
