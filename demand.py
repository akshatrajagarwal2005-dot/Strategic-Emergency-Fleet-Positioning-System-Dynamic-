import pandas as pd
import numpy as np
import osmnx as ox
import networkx as nx

def generate_mock_accident_data(G, num_accidents=1000):
    """
    Generates a mock dataset of accidents using real nodes from the graph.
    Uses a weighted + spread (gaussian) approach for hotspots.
    """
    print("Generating mock accident data with gaussian hotspots...")
    nodes = list(G.nodes(data=True))
    node_ids = [n[0] for n in nodes]
    
    # Select a few random nodes to act as hotspot centers based on node centrality approx
    # (Just pick random nodes to be centers since we aren't hardcoding)
    num_hotspots = 10
    center_indices = np.random.choice(len(nodes), size=num_hotspots, replace=False)
    hotspot_nodes = [nodes[i] for i in center_indices]
    
    accidents = []
    
    # 80% around hotspots (Gaussian spread), 20% uniform noise
    for _ in range(num_accidents):
        if np.random.rand() < 0.8:
            center = np.random.choice(hotspot_nodes)
            c_lon, c_lat = center[1]['x'], center[1]['y']
            
            # Apply Gaussian spread (roughly 1-2 km std dev in degrees ~ 0.01-0.02)
            noise_lon = np.random.normal(0, 0.015)
            noise_lat = np.random.normal(0, 0.015)
            target_lon, target_lat = c_lon + noise_lon, c_lat + noise_lat
        else:
            random_node = nodes[np.random.choice(len(nodes))]
            target_lon, target_lat = random_node[1]['x'], random_node[1]['y']
            
        hour_probs = [0.02]*6 + [0.06]*2 + [0.04]*8 + [0.08]*4 + [0.03]*4
        hour = np.random.choice(24, p=hour_probs)
        
        accidents.append({
            'latitude': target_lat,
            'longitude': target_lon,
            'timestamp': f"2026-03-21T{hour:02d}:00:00Z"
        })
    
    df = pd.DataFrame(accidents)
    df.to_csv("data/mock_accidents.csv", index=False)
    print("Mock accident data saved to data/mock_accidents.csv")
    return df

def load_accident_data(filepath="data/mock_accidents.csv"):
    if not __import__("os").path.exists(filepath):
        return None
    return pd.read_csv(filepath)

def map_accidents_to_nodes(G, df):
    print("Mapping accidents to nearest nodes...")
    nearest_nodes = ox.distance.nearest_nodes(G, X=df['longitude'].values, Y=df['latitude'].values)
    df['node_id'] = nearest_nodes
    return df

def get_demand_distribution(G, df):
    """
    Computes baseline accident probability. Dynamic weighting and spatial smoothing
    are applied selectively.
    """
    node_counts = df['node_id'].value_counts().to_dict()
    demand = {node: 0.0001 for node in G.nodes()} # epsilon
    for node, count in node_counts.items():
        demand[node] += count
        
    # Spatial smoothing: limit to top 5% nodes to avoid heavy recomputation
    sorted_nodes = sorted(node_counts.items(), key=lambda x: x[1], reverse=True)
    top_nodes = [n for n, c in sorted_nodes[:max(1, int(len(sorted_nodes)*0.05))]]
    
    for top_node in top_nodes:
        # Spread 20% of its demand to immediate neighbors
        neighbors = list(G.neighbors(top_node))
        if neighbors:
            spread_amount = (demand[top_node] * 0.2) / len(neighbors)
            for nbr in neighbors:
                demand[nbr] += spread_amount
            demand[top_node] *= 0.8
            
    # Normalize
    total = sum(demand.values())
    for node in demand:
        demand[node] /= total

    return demand

def apply_dynamic_demand_weighting(G, base_demand, current_hour):
    """
    Applies time-of-day and road-type weighting to the base distribution dynamically.
    """
    dynamic_demand = base_demand.copy()
    is_rush_hour = (8 <= current_hour <= 10) or (17 <= current_hour <= 20)
    
    if is_rush_hour:
        # Boost demand on major roads
        for u, v, data in G.edges(data=True):
            hw = data.get('highway', '')
            if isinstance(hw, list):
                hw = hw[0]
            if hw in ['motorway', 'motorway_link', 'trunk', 'primary']:
                dynamic_demand[u] *= 1.2
                dynamic_demand[v] *= 1.2

    # Normalize again
    total = sum(dynamic_demand.values())
    for node in dynamic_demand:
        dynamic_demand[node] /= total
        
    return dynamic_demand

if __name__ == "__main__":
    from graph import load_city_graph
    
    G = load_city_graph("Bangalore, India")
    df = generate_mock_accident_data(G)
    df = map_accidents_to_nodes(G, df)
    dist = get_demand_distribution(G, df, 9) # 9 AM
    print(f"Demand distribution computed for {len(dist)} nodes.")
