"""Runs the released example dynamic_env/main.py headless, with Clarabel in place of Gurobi."""
import argparse
import math

import dpcbf_bench as bench
from safe_control.dynamic_env import main as example
from safe_control.position_control.cbf_qp import CBFQP
from safe_control.utils import env, plotting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drawing', action='store_true', help='keep the (slow) drawing')
    drawing = parser.parse_args().drawing
    setup, loop = CBFQP.setup_control_problem, example.LocalTrackingControllerDyn.run_all_steps
    end = {}

    def setup_with_clarabel(self):
        setup(self)
        self.cbf_controller = bench.DirectQP(self)

    def run_and_note(self, tf=30, write_csv=False):
        if not drawing:
            self.show_animation = False
        steps = []
        step = self.control_step

        def counted():
            steps.append(step())
            return steps[-1]
        self.control_step = counted
        loop(self, tf, write_csv)
        end.update(last=steps[-1], time=len(steps) * self.dt, x=self.robot.X[:2, 0].round(2).tolist())

    CBFQP.setup_control_problem = setup_with_clarabel
    example.LocalTrackingControllerDyn.run_all_steps = run_and_note
    # main.py imports these only when it is started as a script
    example.plotting, example.env, example.math = plotting, env, math
    example.single_agent_main(controller_type={'pos': 'cbf_qp'})
    meaning = {-1: 'goal reached', -2: 'collision or infeasible'}.get(end['last'], 'time limit')
    print(f'[example] dynamic_env/main.py: {meaning} at t = {end["time"]:.2f} s, robot at {end["x"]}')


if __name__ == '__main__':
    main()
