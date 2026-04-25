"""
full_check.py - Comprehensive code + simulation verification
Checks: imports, hospital colors, state machine, dispatch, multi-phase journey,
        position interpolation, tracker, position table, app.py color constants.
"""
import sys, copy, numpy as np

PASS = 0
FAIL = 0

def ok(msg):
    global PASS
    PASS += 1
    print(f"  [PASS] {msg}")

def fail(msg):
    global FAIL
    FAIL += 1
    print(f"  [FAIL] {msg}")

print("=" * 60)
print("  FULL SYSTEM CHECK")
print("=" * 60)

# ─────────────────────────────────────────────────
# 1. MODULE IMPORTS
# ─────────────────────────────────────────────────
print("\n[1] Module imports")
try:
    import ambulance, hospital, tracking, simulation
    import dispatch, graph, demand, optimization, rl_agent
    ok("All 9 modules imported")
except ImportError as e:
    fail(f"Import failed: {e}"); sys.exit(1)

# ─────────────────────────────────────────────────
# 2. APP.PY COLOR CONSTANTS CHECK
# ─────────────────────────────────────────────────
print("\n[2] app.py — colour constant definitions")
import ast, pathlib
src = pathlib.Path("app.py").read_text(encoding="utf-8")
required_colors = {
    "COLOR_HOTSPOT":       "#1E90FF",
    "COLOR_AVAILABLE":     "#00CC44",
    "COLOR_EN_ROUTE":      "#FFA500",
    "COLOR_AT_ACCIDENT":   "#FF0000",
    "COLOR_TO_HOSPITAL":   "#CC00CC",
    "COLOR_REPOSITIONING": "#00CCFF",
    "COLOR_INCIDENT":      "#FF69B4",
    "COLOR_HOSPITAL":      "#FFD700",
}
for name, expected_hex in required_colors.items():
    if expected_hex in src and name in src:
        ok(f"{name} = {expected_hex}")
    else:
        fail(f"{name} missing or wrong color (expected {expected_hex})")

# Ensure old bad colors are GONE
bad_colors = ["#FFFFFF", "#00FF00", "#800080", "#FFFF00", "#FFC0CB"]
for bad in bad_colors:
    # allow in comments
    lines_with_bad = [l for l in src.splitlines() if bad in l and not l.strip().startswith("#")]
    if lines_with_bad:
        fail(f"Old color {bad} still present in non-comment code: {lines_with_bad[0].strip()}")
    else:
        ok(f"Old color {bad} removed cleanly")

# ─────────────────────────────────────────────────
# 3. GRAPH + DEMAND
# ─────────────────────────────────────────────────
print("\n[3] Graph + demand model")
import osmnx as ox
G = ox.load_graphml("data/bangalore_drive.graphml")
ok(f"Graph loaded: {len(G.nodes):,} nodes, {len(G.edges):,} edges")

df = demand.load_accident_data()
if df is None: df = demand.generate_mock_accident_data(G)
df = demand.map_accidents_to_nodes(G, df)
base_demand = demand.get_demand_distribution(G, df)
ok(f"Demand over {len(base_demand):,} nodes")

# ─────────────────────────────────────────────────
# 4. HOSPITAL INITIALIZATION
# ─────────────────────────────────────────────────
print("\n[4] Hospital initialization")
np.random.seed(0)
hospitals = hospital.initialize_hospitals(G, 3)
assert len(hospitals) == 3
ok(f"3 hospitals created")
for h in hospitals:
    lat = G.nodes[h.location]['y']
    lon = G.nodes[h.location]['x']
    assert 12.0 < lat < 14.0 and 77.0 < lon < 78.5, f"{h.id} OOB: ({lat},{lon})"
    ok(f"  {h.id} '{h.name}' at ({lat:.4f}, {lon:.4f}) — within Bangalore")

# ─────────────────────────────────────────────────
# 5. AMBULANCE STATE MACHINE
# ─────────────────────────────────────────────────
print("\n[5] Ambulance state machine")
np.random.seed(42)
fleet = ambulance.initialize_fleet(G, 5)

for a in fleet:
    assert a.status == "AVAILABLE"
    assert a.available == True
    assert a.interpolated_pos is None
    assert a.schedule == []
    assert a.hospital is None
    assert a.accident_node is None
ok("All ambulances initialise cleanly to AVAILABLE with empty schedules")

# ─────────────────────────────────────────────────
# 6. DISPATCH — multi-phase journey assignment
# ─────────────────────────────────────────────────
print("\n[6] Dispatch — assign_emergency_journey")
from graph import get_dynamic_weight_function
nodes = list(base_demand.keys())
# Pick an accident node in the demand distribution
accident_node = nodes[0]

from dispatch import assign_nearest_ambulance
test_fleet = ambulance.initialize_fleet(G, 3)
test_hosp  = hospital.initialize_hospitals(G, 2)
np.random.seed(7)
amb, travel_t, path = assign_nearest_ambulance(
    G, test_fleet, test_hosp, accident_node,
    base_demand, current_time=8*3600, beta=500.0
)

if amb is not None:
    ok(f"Ambulance {amb.id} dispatched — travel time {travel_t:.1f}s")
    assert amb.status == "ON_THE_WAY_TO_ACCIDENT", f"Expected ON_THE_WAY_TO_ACCIDENT, got {amb.status}"
    ok(f"Status immediately set to ON_THE_WAY_TO_ACCIDENT")
    assert len(amb.schedule) > 0
    ok(f"Schedule has {len(amb.schedule)} waypoints")
    assert amb.hospital is not None
    ok(f"Hospital assigned: {amb.hospital.name}")
    # Verify schedule ends with AVAILABLE
    last_status = amb.schedule[-1][2]
    assert last_status == "AVAILABLE", f"Last schedule entry should AVAILABLE, got {last_status}"
    ok("Schedule correctly ends with AVAILABLE")
else:
    fail("No ambulance dispatched — check connectivity")

# ─────────────────────────────────────────────────
# 7. INTERPOLATED POSITION TRACKING
# ─────────────────────────────────────────────────
print("\n[7] Interpolated position tracking")
# Advance time by 60 seconds
if amb is not None:
    amb.update_state(8*3600 + 60, G)
    assert amb.interpolated_pos is not None
    lat, lon = amb.interpolated_pos
    assert 12.0 < lat < 14.0 and 77.0 < lon < 78.5, f"OOB: ({lat}, {lon})"
    ok(f"Interpolated position after 60s: ({lat:.5f}, {lon:.5f}) — within bounds")

# ─────────────────────────────────────────────────
# 8. FULL 10-MINUTE SIMULATION
# ─────────────────────────────────────────────────
print("\n[8] Full 10-minute simulation (5 ambs, 3 hospitals)")
np.random.seed(99)
sim_fleet = ambulance.initialize_fleet(G, 5)
sim_hosps = hospital.initialize_hospitals(G, 3)

gen = simulation.run_simulation_generator(
    G, sim_fleet, sim_hosps, base_demand,
    start_time_seconds=8*3600, duration_seconds=600, timestep=30
)

statuses_seen = set()
last_state = None
tick = 0
positions_all_valid = True

for state in gen:
    last_state = state
    tick += 1
    for a in sim_fleet:
        statuses_seen.add(a.status)
        if a.interpolated_pos:
            lt, ln = a.interpolated_pos
            if not (12.0 < lt < 14.0 and 77.0 < ln < 78.5):
                positions_all_valid = False

ok(f"Simulation ran {tick} ticks cleanly")
print(f"         Statuses observed: {sorted(statuses_seen)}")
assert "AVAILABLE" in statuses_seen
ok("AVAILABLE status confirmed")
assert positions_all_valid
ok("All interpolated positions within Bangalore bbox")

# ─────────────────────────────────────────────────
# 9. TRACKER + POSITION TABLE
# ─────────────────────────────────────────────────
print("\n[9] Tracker and position table")
tracker = last_state['tracker']
table = tracker.get_position_table()
valid_statuses = {"AVAILABLE","ON_THE_WAY_TO_ACCIDENT","AT_ACCIDENT",
                  "GOING_TO_HOSPITAL","REPOSITIONING"}
assert len(table) == 5
ok("Position table has 5 rows")
for row in table:
    assert row['Ambulance ID'] is not None
    assert row['Status'] in valid_statuses, f"Bad status: {row['Status']}"
    assert row['Latitude']  is not None
    assert row['Longitude'] is not None
ok("All rows have valid ID, Status, Lat, Lon")

print("\n  Final Fleet Positions:")
print(f"  {'ID':6} | {'Status':30} | {'Lat':>12} | {'Lon':>12}")
print("  " + "-" * 68)
for row in table:
    print(f"  {row['Ambulance ID']:6} | {row['Status']:30} | {str(row['Latitude']):>12} | {str(row['Longitude']):>12}")

# ─────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────
print()
print("=" * 60)
print(f"  RESULTS: {PASS} PASSED  |  {FAIL} FAILED")
print("=" * 60)
if FAIL == 0:
    print("  ALL CHECKS PASSED — SYSTEM IS FULLY WORKING")
else:
    print("  SOME CHECKS FAILED — SEE ABOVE")
    sys.exit(1)
