import osmnx as ox
import networkx as nx

def load_city_graph(place_name="Bangalore, India"):
    """
    Loads the drive network for a given place.
    """
    print(f"Loading road network for {place_name}...")
    # Fetch the graph from OSM
    G = ox.graph_from_place(place_name, network_type="drive")
    print(f"Network loaded: {len(G.nodes)} nodes, {len(G.edges)} edges.")
    return G

def add_travel_times(G):
    """
    Imputes speeds and adds travel times for all edges.
    weight='travel_time' will be used for shortest path algorithms.
    """
    print("Imputing speeds and adding travel times...")
    # Add edge speeds (kph) based on highway type
    G = ox.add_edge_speeds(G)
    # Add travel times (seconds) based on edge length/speed
    G = ox.add_edge_travel_times(G)
    print("Travel times added to edges.")
    return G

def get_dynamic_weight_function(current_hour, traffic_multiplier=1.0):
    """
    Returns a function that computes dynamic travel time for an edge
    based on the current hour (e.g., simulating rush hour traffic delays)
    and an optional override multiplier.
    """
    def weight_func(u, v, data):
        base_time = data.get('travel_time', 1.0) * traffic_multiplier
        is_rush = (8 <= current_hour <= 10) or (17 <= current_hour <= 20)
        if is_rush:
            hw = data.get('highway', '')
            if isinstance(hw, list):
                hw = hw[0]
            if hw in ['motorway', 'motorway_link', 'trunk', 'primary']:
                return base_time * 1.5 # 50% slower on major roads
            return base_time * 1.2 # 20% slower on other roads
        return base_time
    return weight_func

if __name__ == "__main__":
    # Test graph loading and save for faster testing later
    G = load_city_graph("Bangalore, India")
    G = add_travel_times(G)
    
    # Save to graphml to avoid re-downloading during testing
    filepath = "data/bangalore_drive.graphml"
    import os
    os.makedirs("data", exist_ok=True)
    ox.save_graphml(G, filepath=filepath)
    print(f"Graph saved to {filepath}")
