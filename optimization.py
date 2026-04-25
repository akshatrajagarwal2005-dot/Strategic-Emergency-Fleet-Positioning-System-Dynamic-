import networkx as nx
from graph import get_dynamic_weight_function

def calculate_uncovered_risk(G, ambulances, demand_distribution, current_time, traffic_multiplier=1.0):
    """
    Computes a metric representing the system's uncovered risk score.
    It estimates the total expected response time across the network,
    weighted by the demand probability.
    """
    available_locs = [a.location for a in ambulances if a.available]
    if not available_locs:
        return float('inf')
        
    current_hour = int((current_time / 3600) % 24)
    weight_func = get_dynamic_weight_function(current_hour, traffic_multiplier)
    
    total_risk_score = 0.0
    
    # In a real large network, calculating all-pairs shortest path is too slow.
    # We approximate by looking at the top N demand nodes only.
    sorted_nodes = sorted(demand_distribution.items(), key=lambda x: x[1], reverse=True)
    top_nodes = [n for n, p in sorted_nodes[:100]] # Top 100 risk nodes
    
    # We want distance FROM ambulance TO demand node
    # Since we evaluate multiple demand nodes from multiple ambulances,
    # we can run multi-source dijkstra from all available ambulances ONCE!
    # Because we want "nearest available ambulance" to each demand node.
    costs, _ = nx.multi_source_dijkstra(G, available_locs, weight=weight_func)
    
    for node in top_nodes:
        if node in costs:
            # Expected response time = travel_time * probability
            total_risk_score += costs[node] * demand_distribution[node]
        else:
            # If unreachable, add a heavy penalty
            total_risk_score += 10000 * demand_distribution[node]
            
    return total_risk_score

def reposition_ambulances(G, ambulances, demand_distribution, current_time, traffic_multiplier=1.0):
    """
    Repositions available ambulances using a greedy, graph-based heuristic.
    Penalizes placing ambulances too close to each other to maintain coverage.
    """
    available_ambulances = [amb for amb in ambulances if amb.available]
    k = len(available_ambulances)
    
    if k == 0:
        return
        
    print(f"Repositioning {k} available ambulances (Graph-based coverage)...")
    
    current_hour = int((current_time / 3600) % 24)
    weight_func = get_dynamic_weight_function(current_hour, traffic_multiplier)

    # 1. Identify Candidate Hotspots
    # We pick the top 50 highest demand nodes as candidates
    sorted_nodes = sorted(demand_distribution.items(), key=lambda x: x[1], reverse=True)
    candidate_nodes = [n for n, p in sorted_nodes[:50]]
    
    # 2. Greedily Assign to Maximize Coverage
    # Start with empty placement
    chosen_locations = []
    
    for _ in range(k):
        best_candidate = None
        best_score = float('-inf')
        
        for cand in candidate_nodes:
            # Evaluate how good this candidate is.
            # Base value is its demand probability
            score = demand_distribution.get(cand, 0) * 1000
            
            # Penalize if it's too close to already chosen locations
            # We use straight-line approximation here for speed inside the loop,
            # or pre-computed graph distances if feasible.
            penalty = 0
            if chosen_locations:
                for loc in chosen_locations:
                    # Simple euclidean proxy for fast penalty calculation
                    lx, ly = G.nodes[loc]['x'], G.nodes[loc]['y']
                    cx, cy = G.nodes[cand]['x'], G.nodes[cand]['y']
                    dist_sq = (lx - cx)**2 + (ly - cy)**2
                    # If heavily clustered (e.g. within ~1km ~ 0.01 deg) -> huge penalty
                    if dist_sq < 0.0001: 
                        penalty += 10000 
                    else:
                        penalty += 1.0 / (dist_sq + 1e-9)
            
            final_score = score - penalty
            if final_score > best_score:
                best_score = final_score
                best_candidate = cand
        
        if best_candidate is not None:
            chosen_locations.append(best_candidate)
            candidate_nodes.remove(best_candidate)
            
    # 3. Assign ambulances to chosen locations
    # Match nearest chosen_location to ambulance using simple routing
    unassigned_ambs = available_ambulances.copy()
    for target in chosen_locations:
        if not unassigned_ambs:
            break
            
        best_amb = None
        min_cost = float('inf')
        
        # We need travel time from amb to target
        # Reverse graph to run single_source_dijkstra from target TO all unassigned
        rev_G = G.reverse(copy=False)
        costs, paths = nx.single_source_dijkstra(rev_G, target, weight=weight_func)
        
        for amb in unassigned_ambs:
            if amb.location in costs:
                if costs[amb.location] < min_cost:
                    min_cost = costs[amb.location]
                    best_amb = amb
                    
        if best_amb is not None:
            # Dispatch uses travel time. Service time for repositioning is basically 0.
            path_to_target = paths[best_amb.location][::-1]
            best_amb.assign_reposition(G, current_time, path_to_target, weight_func)
            unassigned_ambs.remove(best_amb)
