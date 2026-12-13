import random
from pathlib import Path

import pandas as pd
import streamlit as st

from scheduler.algorithms.ga import ga
from scheduler.algorithms.ma import ma
from scheduler.baselines import fcfs, random_alloc
from scheduler.core.fitness import make_fitness
from scheduler.core.interface import run_checked
from scheduler.evaluation.metrics import evaluate
from scheduler.simulation.workload_generator import load_workload

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
SCENARIOS = {"Small": "small_workload.json", "Medium": "medium_workload.json",
             "Large": "large_workload.json"}

st.set_page_config(page_title="Cloud Task Scheduling", layout="wide")
st.title("Cloud Task Scheduling: GA vs MA vs FCFS vs Random")

# ---- inputs ----
scenario = st.sidebar.selectbox("Scenario", list(SCENARIOS))
tasks, vms = load_workload(str(DATA_DIR / SCENARIOS[scenario]))
chosen = st.sidebar.multiselect("Algorithms", ["FCFS", "Random", "GA", "MA"],
                                default=["FCFS", "Random", "GA", "MA"])
pop = st.sidebar.slider("Population size", 10, 100, 30)
gens = st.sidebar.slider("Generations", 10, 200, 50)
seed = st.sidebar.number_input("Seed", min_value=0, value=1, step=1)

with st.expander("Tasks and VMs (editable)"):
    tasks = pd.DataFrame(tasks)
    vms = pd.DataFrame(vms)
    tasks = st.data_editor(tasks, num_rows="dynamic", key="tasks").to_dict("records")
    vms = st.data_editor(vms, num_rows="dynamic", key="vms").to_dict("records")

# ---- run ----
if st.button("Run"):
    if not chosen:
        st.warning("Choose at least one algorithm.")
    else:
        score = make_fitness(tasks, vms)
        funcs = {
            "FCFS": fcfs.run,
            "Random": random_alloc.run,
            "GA": lambda t, v: ga.run(t, v, pop_size=pop, generations=gens),
            "MA": lambda t, v: ma.run(t, v, pop_size=pop, generations=gens, fitness_fn=score, seed=int(seed)),
        }
        rows = {}
        for name in chosen:
            random.seed(int(seed))
            try:
                allocation = run_checked(funcs[name], tasks, vms)
                rows[name] = evaluate(tasks, vms, allocation)
            except ValueError as err:
                st.error(f"{name}: {err}")
        if rows:
            table = pd.DataFrame(rows).T
            st.subheader("Results")
            st.dataframe(table)
            st.subheader("Makespan")
            st.bar_chart(table["makespan"])
            st.subheader("Total cost")
            st.bar_chart(table["total_cost"])
