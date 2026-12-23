# Headless replication of the simulation study of
#   "Beyond Collision Cones: Dynamic Obstacle Avoidance for Nonholonomic Robots
#    via Dynamic Parabolic Control Barrier Functions" (ICRA 2026).
#
# Build:  docker build -t safe_control:demo .
# Run:    docker run --rm safe_control:demo                 (about 8 min with 3 CPUs)
# Full:   docker run --rm -v "$PWD/out:/out" -e OUT_DIR=/out safe_control:demo full
# Quick:  docker run --rm safe_control:demo quick           (about 1 min, no verdict on the rates)
#
# No Gurobi: the CBF-QP is solved with Clarabel (see docker/dpcbf_bench.py).
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_RETRIES=10 PIP_DEFAULT_TIMEOUT=60 \
    MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

RUN pip install numpy==1.26.4 scipy==1.13.1
RUN pip install matplotlib==3.9.2 shapely==2.0.7
RUN pip install casadi==3.6.7
RUN pip install clarabel==0.9.0 osqp==0.6.7.post3 cvxpy==1.5.3

WORKDIR /opt/safe_control
COPY . /opt/safe_control
# Editable, as in the README; --no-deps leaves out gurobipy and do-mpc, which the CBF-QP does not need.
RUN pip install --no-deps -e .

RUN useradd --create-home demo
USER demo
WORKDIR /home/demo
ENTRYPOINT ["bash", "/opt/safe_control/docker/run_demo.sh"]
CMD ["demo"]
