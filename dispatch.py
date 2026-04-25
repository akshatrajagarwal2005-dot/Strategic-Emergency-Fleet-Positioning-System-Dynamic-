import networkx as nx
from graph import get_dynamic_weight_function

def assign_nearest_ambulance(G, ambulances, hospitals, demand_node, demand_distribution, current_time, beta=500.0, traffic_multiplier=1.0):
    """
    Finds the best available ambulance to dispatch.
    Uses coverage-aware dispatch: cost = travel_time + beta * risk_penalty.
    risk_penalty ensures we don't pull ambulances away from high-risk hotspots if possible.
    """
    available_ambulances = [amb for amb in ambulances if amb.available]
    if not available_ambulances:
        print(f"Warning: No available ambulances at time {current_time:.1f}s!")
        return None, float('inf'), []

    best_ambulance = None
    min_cost = float('inf')
    best_travel_time = 0
    best_path = []

    # Get current hour for dynamic traffic
    current_hour = int((current_time / 3600) % 24)
    weight_func = get_dynamic_weight_function(current_hour, traffic_multiplier)
    
    try:
        # Find shortest paths from all nodes to demand_node
        # Reverse the graph because OSMnx drive graphs are directed and we want path TO demand_node
        rev_G = G.reverse(copy=False)
        costs, paths = nx.single_source_dijkstra(rev_G, demand_node, weight=weight_func)
        
        for amb in available_ambulances:
            if amb.location in costs:
                travel_time = costs[amb.location]
                risk_penalty = demand_distribution.get(amb.location, 0.0)
                
                # Formula: higher risk at current loc = higher penalty
                cost = travel_time + (beta * risk_penalty)
                
                if cost < min_cost:
                    min_cost = cost
                    best_travel_time = travel_time
                    best_ambulance = amb
                    best_path = paths[amb.location][::-1]

        if best_ambulance is not None:
            # 2. Find nearest hospital from the accident node
            costs_to_hosp, paths_to_hosp = nx.single_source_dijkstra(G, demand_node, weight=weight_func)
            best_hospital = None
            min_hosp_cost = float('inf')
            
            for h in hospitals:
                if h.location in costs_to_hosp and costs_to_hosp[h.location] < min_hosp_cost:
                    min_hosp_cost = costs_to_hosp[h.location]
                    best_hospital = h

            if best_hospital is None:
                # Fallback if no hospital reachable
                best_hospital = hospitals[0]
                fallback_path = [demand_node]
                hosp_path = fallback_path
            else:
                hosp_path = paths_to_hosp[best_hospital.location]
                
            service_duration = 600 # 10 mins on-scene

            # Dispatch the absolute best ambulance considering coverage risk
            best_ambulance.assign_emergency_journey(
                G, current_time, best_path, service_duration, 
                best_hospital, hosp_path, weight_func
            )
            return best_ambulance, best_travel_time, best_path
        else:
            print(f"No reachable ambulance for node {demand_node}.")
            return None, float('inf'), []
            
    except Exception as e:
        print(f"Error during optimization: {e}")
        return None, float('inf'), []

if __name__ == "__main__":
    pass
