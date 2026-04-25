import osmnx as ox
import matplotlib.pyplot as plt
import os
import networkx as nx
import numpy as np
from graph import load_city_graph, add_travel_times
from demand import generate_mock_accident_data, load_accident_data, map_accidents_to_nodes, get_demand_distribution, apply_dynamic_demand_weighting
from ambulance import initialize_fleet
from hospital import initialize_hospitals
from simulation import run_simulation
from tracking import AmbulanceTracker, getAmbulancePosition

def plot_system_state(G, ambulances, demand_distribution, filename="system_state.png"):
    """
    Plots the city graph, ambulance locations (red), and high-demand nodes (blue).
    """
    print(f"Generating visualization: {filename}...")
    fig, ax = ox.plot_graph(G, show=False, close=False, edge_color='#999999', edge_alpha=0.2, node_size=0)
    
    # Plot top 5% demand nodes
    sorted_nodes = sorted(demand_distribution.items(), key=lambda item: item[1], reverse=True)
    top_nodes = [node for node, prob in sorted_nodes[:max(1, int(len(sorted_nodes)*0.05))]]
    
    hx = [G.nodes[n]['x'] for n in top_nodes]
    hy = [G.nodes[n]['y'] for n in top_nodes]
    ax.scatter(hx, hy, c='blue', s=10, alpha=0.5, label='High Demand Nodes')
    
    # Plot ambulances
    ax_coords = [G.nodes[a.location]['x'] for a in ambulances]
    ay_coords = [G.nodes[a.location]['y'] for a in ambulances]
    ax.scatter(ax_coords, ay_coords, c='red', s=50, marker='+', zorder=5, label='Ambulances')
    
    plt.legend()
    plt.title("Ambulance Repositioning System - Bangalore")
    
    os.makedirs("output", exist_ok=True)
    plt.savefig(f"output/{filename}", dpi=300)
    print(f"Map saved to output/{filename}")

def main():
    print("--- 🚑 Dynamic Ambulance Repositioning System (v2.0) 🚑 ---")
    
    # 1. Load Data
    filepath = "data/bangalore_drive.graphml"
    if os.path.exists(filepath):
        print("Loading saved graph...")
        G = ox.load_graphml(filepath)
    else:
        G = load_city_graph("Bangalore, India")
        G = add_travel_times(G)
        os.makedirs("data", exist_ok=True)
        ox.save_graphml(G, filepath)
    
    # 2. Setup Demand Modeling
    df = load_accident_data()
    if df is None:
        df = generate_mock_accident_data(G)
    
    df = map_accidents_to_nodes(G, df)
    base_demand = get_demand_distribution(G, df)
    
    # 3. Initialize Fleet
    num_ambulances = 10
    hospitals = initialize_hospitals(G, 3)
    
    # 4. Run Simulation - Dynamic Repositioning
    start_time_seconds = 8 * 3600  # Start at 8 AM
    duration_seconds = 2 * 3600    # Run for 2 hours
    
    print("\n[Dynamic Repositioning Evaluation (Graph Greedy coverage)]")
    dynamic_fleet = initialize_fleet(G, num_ambulances)
    initial_locations = [a.location for a in dynamic_fleet] # Save for static
    
    np.random.seed(42) # Fix seed for fair comparison
    avg_rt_dyn, max_rt_dyn, risk_dyn, _ = run_simulation(
        G, dynamic_fleet, hospitals, base_demand, start_time_seconds, duration_seconds, timestep=60
    )
    plot_system_state(G, dynamic_fleet, base_demand, "system_state_dynamic.png")

    # 5. Demonstrate Real-Time Position Tracking
    print("\n" + "=" * 60)
    print("📍 AMBULANCE POSITION TRACKING DEMO")
    print("=" * 60)

    tracker = AmbulanceTracker(G, dynamic_fleet)
    tracker.log_positions(label="[Post-Simulation] ")

    # Demonstrate getAmbulancePosition() for each ambulance
    print("\n--- Individual Position Lookups ---")
    for amb in dynamic_fleet:
        pos = getAmbulancePosition(tracker, amb.id)
        if pos:
            print(f"  getAmbulancePosition({amb.id}) → ({pos[0]:.6f}, {pos[1]:.6f})")

    print("\n✅ Position tracking integration complete.")
    
if __name__ == "__main__":
    main()
