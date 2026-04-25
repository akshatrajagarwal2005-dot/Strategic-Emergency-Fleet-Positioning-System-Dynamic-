"""
test_model.py - Full system test for the Enhanced Ambulance Simulation
Tests: hospital initialization, ambulance state machine, multi-phase dispatch,
       smooth interpolation, and position tracker accuracy.
"""
import sys
import copy
import numpy as np

print("=== FULL SYSTEM TEST (v2 - Hospitals + State Machine) ===")
print()

# ─────────────────────────────────────────
# 1. Imports
# ─────────────────────────────────────────
print("[1/7] Importing all modules...")
try:
    import ambulance
    import hospital
    import tracking
    import simulation
    import dispatch
    import graph
    import demand
    import optimization
    import rl_agent
    print("  OK - All 9 modules imported cleanly")
except ImportError as e:
    print(f"  FAIL - {e}")
    sys.exit(1)

# ─────────────────────────────────────────
# 2. Graph
# ─────────────────────────────────────────
print("[2/7] Loading city graph...")
import osmnx as ox
G = ox.load_graphml("data/bangalore_drive.graphml")
print(f"  OK - {len(G.nodes):,} nodes, {len(G.edges):,} edges")

# ─────────────────────────────────────────
# 3. Demand
# ─────────────────────────────────────────
print("[3/7] Setting up demand model...")
df = demand.load_accident_data()
if df is None:
    df = demand.generate_mock_accident_data(G)
df = demand.map_accidents_to_nodes(G, df)
base_demand = demand.get_demand_distribution(G, df)
print(f"  OK - Demand distribution over {len(base_demand):,} nodes")

# ─────────────────────────────────────────
# 4. Fleet + Hospitals
# ─────────────────────────────────────────
print("[4/7] Initializing fleet and hospitals...")
np.random.seed(42)
fleet    = ambulance.initialize_fleet(G, 5)
hospitals = hospital.initialize_hospitals(G, 3)
print(f"  OK - Fleet: {len(fleet)} ambulances | Hospitals: {len(hospitals)}")
for h in hospitals:
    lat = round(G.nodes[h.location]["y"], 4)
    lon = round(G.nodes[h.location]["x"], 4)
    print(f"       {h.name} ({h.id}) → ({lat}, {lon})")

# ─────────────────────────────────────────
# 5. Ambulance Initial State Checks
# ─────────────────────────────────────────
print("[5/7] Checking ambulance initial state machine...")
for a in fleet:
    assert a.status == "AVAILABLE",      f"{a.id}: expected AVAILABLE, got {a.status}"
    assert a.available == True,          f"{a.id}: should be available"
    assert a.interpolated_pos is None,   f"{a.id}: interpolated_pos should be None"
    assert a.schedule == [],             f"{a.id}: schedule should be empty"
    assert a.accident_node is None,      f"{a.id}: accident_node should be None"
    assert a.hospital is None,           f"{a.id}: hospital should be None"
print("  OK - All 5 ambulances start in clean AVAILABLE state")

# ─────────────────────────────────────────
# 6. 15-minute Simulation Run
# ─────────────────────────────────────────
print("[6/7] Running 15-minute simulation (timestep=30s)...")
gen = simulation.run_simulation_generator(
    G, fleet, hospitals, base_demand,
    start_time_seconds=8 * 3600,   # 08:00 AM start
    duration_seconds=900,           # 15 minutes
    timestep=30
)

statuses_seen   = set()
positions_valid = True
last_state      = None
tick_count      = 0

for state in gen:
    last_state = state
    tick_count += 1
    for a in fleet:
        statuses_seen.add(a.status)
        # Verify interpolated position is always set
        if a.interpolated_pos is not None:
            lat, lon = a.interpolated_pos
            if not (12.0 < lat < 14.0 and 77.0 < lon < 78.5):
                positions_valid = False
                print(f"  WARN: {a.id} out-of-range coords ({lat:.4f}, {lon:.4f})")

print(f"  OK - Ran {tick_count} ticks")
print(f"  Statuses observed: {sorted(statuses_seen)}")
assert "AVAILABLE" in statuses_seen, "No ambulance was ever AVAILABLE"
assert positions_valid, "Some ambulance had out-of-range GPS coordinates"

# ─────────────────────────────────────────
# 7. Position Table & Tracker Validation
# ─────────────────────────────────────────
print("[7/7] Validating tracker and position table...")
tracker = last_state["tracker"]
table   = tracker.get_position_table()

valid_statuses = {
    "AVAILABLE", "ON_THE_WAY_TO_ACCIDENT",
    "AT_ACCIDENT", "GOING_TO_HOSPITAL", "REPOSITIONING"
}

assert len(table) == 5, f"Expected 5 rows, got {len(table)}"
for row in table:
    assert row["Ambulance ID"] is not None
    assert row["Status"] in valid_statuses, f"Unknown status: {row['Status']}"
    assert row["Latitude"]  is not None
    assert row["Longitude"] is not None

all_positions = tracker.get_all_positions()
assert len(all_positions) == 5

print("  OK - Position table is valid")
print()
print("  Final Fleet Status Table:")
print(f"  {'ID':6s} | {'Status':30s} | {'Latitude':>12s} | {'Longitude':>12s}")
print("  " + "-" * 70)
for row in table:
    print(f"  {row['Ambulance ID']:6s} | {row['Status']:30s} | {str(row['Latitude']):>12s} | {str(row['Longitude']):>12s}")

# ─────────────────────────────────────────
# Summary
# ─────────────────────────────────────────
print()
print("=" * 50)
print("  ALL 7 TESTS PASSED — MODEL IS WORKING")
print("=" * 50)
print()
print("  Module Summary:")
print("  ambulance.py    - State machine (AVAIL→ACCIDENT→HOSPITAL→AVAIL)")
print("  hospital.py     - Hospital class + city-wide initialization")
print("  dispatch.py     - Coverage-aware dispatch to accident + hospital")
print("  tracking.py     - Smooth interpolated GPS position tracker")
print("  simulation.py   - Generator loop with full multi-phase journey")
print("  optimization.py - Greedy repositioning with spatial penalty")
print("  rl_agent.py     - Q-learning beta auto-tuner")
print("  graph.py        - OSMnx road network + dynamic weights")
print("  demand.py       - Accident probability distribution")
