"""
Generate synthetic demo data for the MINLP-GCN pipeline.

This script creates all necessary data files so that a new user can run the full
pipeline (graph parsing -> classical training -> GCN training -> experiment)
without any real solver data.

Usage:
    python test/generate_demo_data.py

Generated files:
    test/data/demo/modelgraph/demo/   - 20 synthetic .graph files
    test/data/feature/feature_outline.csv - Feature schema (10 features)
    test/data/feature/feature_demo.dat    - Feature values for demo instances
    test/data/trace/demo_configA          - Trace file for config A (baseline)
    test/data/trace/demo_configB          - Trace file for config B (alternative)
"""

import os
import random
import math

random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

NUM_INSTANCES = 20
NUM_FEATURES = 10  # IDs 0..9; IDs 0,1 are library/problem name columns in .dat

# Feature names (IDs 2-9 are actual numeric features; 0=library, 1=problem)
FEATURE_NAMES = {
    0: "library",
    1: "problem",
    2: "num_variables",
    3: "num_constraints",
    4: "num_integers",
    5: "num_nonlinear_terms",
    6: "max_degree",
    7: "density",
    8: "bound_range",
    9: "obj_coefficient_range",
}

PROBLEM_NAMES = ["prob{:02d}".format(i) for i in range(1, NUM_INSTANCES + 1)]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def generate_graph_file(prob_name, graph_dir):
    """Generate a small synthetic .graph file for a demo MINLP instance."""
    nvar = random.randint(3, 8)
    ncons = random.randint(2, 5)
    nope = random.randint(1, 3)

    lines = []

    # Variables
    lines.append("$V")
    var_names = ["x{}".format(i + 1) for i in range(nvar)]
    for vname in var_names:
        lb = round(random.uniform(-5, 0), 1)
        ub = round(lb + random.uniform(1, 10), 1)
        vtype = random.choice([1, 2, 3])  # Binary, Integer, Continuous
        objc = round(random.uniform(-2, 2), 2)
        lines.append("{} {} {} {} {}".format(vname, lb, ub, vtype, objc))

    # Constraints
    lines.append("")
    lines.append("$C")
    for ci in range(ncons):
        cname = "c{}".format(ci + 1)
        sense = random.randint(1, 3)
        lb_val = round(random.uniform(-10, 0), 1)
        ub_val = round(random.uniform(1, 20), 1)
        lines.append("{} {} {} {}".format(cname, sense, lb_val, ub_val))
        # Each constraint involves 2-3 variables
        involved = random.sample(var_names, min(random.randint(2, 3), nvar))
        for j, v in enumerate(involved):
            coef = round(random.uniform(-3, 3), 2)
            if coef == 0:
                coef = 1.0
            suffix = " /" if j == len(involved) - 1 else ""
            lines.append("{} {}{}".format(v, coef, suffix))

    # Operators
    lines.append("")
    lines.append("$O")
    op_types = [2, 5, 6]  # Multiply, Power, Monomial
    for oi in range(nope):
        result_var = var_names[min(oi, nvar - 1)]
        op = random.choice(op_types)
        if op == 6:
            power = random.choice([2.0, 3.0])
            operand = random.choice(var_names)
            lines.append("{} O{}${} {}".format(result_var, op, power, operand))
        elif op == 2:
            operands = random.sample(var_names, min(2, nvar))
            lines.append("{} O{} {}".format(result_var, op, " ".join(operands)))
        else:
            power = random.choice([2.0, 0.5])
            operand = random.choice(var_names)
            lines.append("{} O{}${} {}".format(result_var, op, power, operand))

    filepath = os.path.join(graph_dir, "{}.graph".format(prob_name))
    with open(filepath, "w") as f:
        f.write("\n".join(lines) + "\n")


def generate_feature_outline(feature_dir):
    """Generate feature_outline.csv mapping feature IDs to names."""
    filepath = os.path.join(feature_dir, "feature_outline.csv")
    with open(filepath, "w") as f:
        f.write("ID,Feature\n")
        for fid in sorted(FEATURE_NAMES.keys()):
            f.write("{},{}\n".format(fid, FEATURE_NAMES[fid]))


def generate_feature_data(feature_dir, prob_names):
    """Generate feature_demo.dat with synthetic feature values."""
    filepath = os.path.join(feature_dir, "feature_demo.dat")
    with open(filepath, "w") as f:
        for prob in prob_names:
            row = ["demo", prob]  # columns 0 (library) and 1 (problem name)
            # columns 2-9: numeric features
            row.append(str(random.randint(3, 50)))      # num_variables
            row.append(str(random.randint(2, 30)))       # num_constraints
            row.append(str(random.randint(0, 20)))       # num_integers
            row.append(str(random.randint(0, 15)))       # num_nonlinear_terms
            row.append(str(random.randint(1, 4)))        # max_degree
            row.append(str(round(random.uniform(0, 1), 4)))  # density
            row.append(str(round(random.uniform(1, 100), 2)))  # bound_range
            row.append(str(round(random.uniform(0.01, 10), 2)))  # obj_coef_range
            f.write(",".join(row) + "\n")


def generate_trace_file(trace_dir, trace_name, prob_names, time_func):
    """
    Generate a synthetic solver trace file.

    The trace format: each line has 300+ comma-separated fields.
    - Fields 0..20 are header fields (we fill with placeholders)
    - h=21, so:
      h+1  = field 22 = problem name
      h+2  = field 23 = ncons
      h+3  = field 24 = nvar
      h+5  = field 26 = n (total variables including introduced)
      h+6  = field 27 = LB
      h+7  = field 28 = UB
      h+11 = field 32 = iter
      h+15 = field 36 = time
      h+281 = field 302 = nnz
    Total fields needed: at least 415 (indices 0..414, covering h+extra_id where extra_id=393)
    """
    filepath = os.path.join(trace_dir, trace_name)
    with open(filepath, "w") as f:
        for prob in prob_names:
            fields = ["0"] * 415  # placeholder fields

            nvar = random.randint(3, 50)
            ncons = random.randint(2, 30)
            n_total = nvar + random.randint(0, 10)
            lb = round(random.uniform(-100, 0), 4)
            ub = round(lb + random.uniform(0.1, 50), 4)
            iters = random.randint(10, 5000)
            solve_time = time_func(prob)
            nnz = random.randint(10, 500)

            h = 21
            fields[h + 1] = prob
            fields[h + 2] = str(ncons)
            fields[h + 3] = str(nvar)
            fields[h + 5] = str(n_total)
            fields[h + 6] = str(lb)
            fields[h + 7] = str(ub)
            fields[h + 11] = str(iters)
            fields[h + 15] = str(round(solve_time, 2))
            fields[h + 281] = str(nnz)

            f.write(",".join(fields) + "\n")


def main():
    print("Generating synthetic demo data...")

    # 1. Model graph files
    graph_dir = os.path.join(DATA_DIR, "demo", "modelgraph", "demo")
    ensure_dir(graph_dir)
    for prob in PROBLEM_NAMES:
        generate_graph_file(prob, graph_dir)
    print("  Created {} graph files in {}".format(NUM_INSTANCES, graph_dir))

    # 2. Feature outline
    feature_dir = os.path.join(DATA_DIR, "feature")
    ensure_dir(feature_dir)
    generate_feature_outline(feature_dir)
    print("  Created feature_outline.csv in {}".format(feature_dir))

    # 3. Feature data
    generate_feature_data(feature_dir, PROBLEM_NAMES)
    print("  Created feature_demo.dat in {}".format(feature_dir))

    # 4. Trace files — two configurations with different time distributions
    #    Config A: baseline solver — moderate times
    #    Config B: alternative  — faster on some instances, slower on others
    trace_dir = os.path.join(DATA_DIR, "trace")
    ensure_dir(trace_dir)

    # Assign each problem a "character" to create meaningful classification labels
    random.seed(42)
    prob_base_times = {}
    for prob in PROBLEM_NAMES:
        prob_base_times[prob] = random.uniform(5, 400)

    def time_config_a(prob):
        return prob_base_times[prob]

    def time_config_b(prob):
        # Some problems benefit (faster), some don't (slower)
        idx = PROBLEM_NAMES.index(prob)
        if idx % 3 == 0:
            # Config B is significantly faster
            return prob_base_times[prob] * random.uniform(0.3, 0.7)
        elif idx % 3 == 1:
            # Config B is significantly slower
            return prob_base_times[prob] * random.uniform(1.5, 3.0)
        else:
            # Roughly tied
            return prob_base_times[prob] * random.uniform(0.9, 1.1)

    generate_trace_file(trace_dir, "demo_configA", PROBLEM_NAMES, time_config_a)
    generate_trace_file(trace_dir, "demo_configB", PROBLEM_NAMES, time_config_b)
    print("  Created trace files: demo_configA, demo_configB in {}".format(trace_dir))

    print("\nDone! You can now run the demo pipeline. See README.md for instructions.")


if __name__ == "__main__":
    main()
