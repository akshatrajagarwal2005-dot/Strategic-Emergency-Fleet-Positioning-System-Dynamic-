import numpy as np
import copy
from dispatch import assign_nearest_ambulance
from optimization import reposition_ambulances, calculate_uncovered_risk
from demand import apply_dynamic_demand_weighting
from rl_agent import RLAgent
from tracking import AmbulanceTracker

def run_simulation_generator(G, ambulances, hospitals, base_demand, start_time_seconds, duration_seconds=3600*4, timestep=60, traffic_multiplier=1.0, manual_beta=None):
    """
    Generator version of the simulation for Streamlit integration and RL.
    Yields the current state of the simulation at every step.
    Runs a parallel static baseline for live % improvement comparison.
    """
    current_time = start_time_seconds
    end_time = start_time_seconds + duration_seconds
    
    response_times = []
    uncovered_risks = []
    
    # Baseline trackers
    static_ambulances = copy.deepcopy(ambulances)
    static_response_times = []
    
    nodes = list(base_demand.keys())
    accidents_per_second = 10.0 / 3600.0  # ~10 per hour
    
    agent = RLAgent(actions=[50, 100, 500, 1000], epsilon=0.2, alpha=0.1)
    current_beta = manual_beta if manual_beta is not None else 500.0
    
    step_count = 0
    last_risk_score = 1000.0 
    total_incidents = 0
    active_incidents = [] # Lat, Lon to display on map

    # --- Position Tracking ---
    tracker = AmbulanceTracker(G, ambulances)
    
    while current_time < end_time:
        # 1. Update ambulance states
        for a in ambulances:
            a.update_state(current_time, G)
        for sa in static_ambulances:
            sa.update_state(current_time, G)

        # Update ambulance positions after state changes
        tracker.update_positions()
            
        current_hour = int((current_time / 3600) % 24)
        dynamic_demand = apply_dynamic_demand_weighting(G, base_demand, current_hour)
        
        # Calculate Uncovered Risk Score occasionally
        if step_count % 5 == 0:
            last_risk_score = calculate_uncovered_risk(G, ambulances, dynamic_demand, current_time, traffic_multiplier)
            uncovered_risks.append(last_risk_score)
            
            if manual_beta is None:
                current_beta, _ = agent.get_action(current_hour, last_risk_score)
            else:
                current_beta = manual_beta
            
        # 2. Simulate accidents
        prob_accident = accidents_per_second * timestep
        active_incidents = [] # Refresh UI incidents slightly per tick (or keep recent memory)
        
        # Simulate Poisson (approx via random)
        if np.random.rand() < prob_accident:
            total_incidents += 1
            probs = list(dynamic_demand.values())
            accident_node = np.random.choice(nodes, p=probs)
            
            active_incidents.append(accident_node)
            
            # --- Dynamic Dispatch ---
            amb, time_taken, path = assign_nearest_ambulance(
                G, ambulances, hospitals, accident_node, dynamic_demand, current_time, 
                beta=float(current_beta), traffic_multiplier=traffic_multiplier
            )
            if amb:
                response_times.append(time_taken)
                
            # --- Static Baseline Dispatch ---
            s_amb, s_time_taken, _ = assign_nearest_ambulance(
                G, static_ambulances, hospitals, accident_node, dynamic_demand, current_time, 
                beta=float(current_beta), traffic_multiplier=traffic_multiplier
            )
            if s_amb:
                static_response_times.append(s_time_taken)
                
        # 3. Reposition Idle Fleets (Dynamic Only)
        if step_count > 0 and step_count % 15 == 0:
            reposition_ambulances(G, ambulances, dynamic_demand, current_time, traffic_multiplier)
            # Re-update positions after repositioning
            tracker.update_positions()

        # Log positions to console every 10 steps to avoid excessive output
        if step_count % 10 == 0:
            hour_log = int((current_time / 3600) % 24)
            min_log = int((current_time % 3600) // 60)
            tracker.log_positions(label=f"[{hour_log:02d}:{min_log:02d}] ")

        current_time += timestep
        step_count += 1
        
        # Calculate metrics
        avg_rt = sum(response_times)/len(response_times) if response_times else 0.0
        avg_rt_static = sum(static_response_times)/len(static_response_times) if static_response_times else 0.0
        
        # SLA: % under 8 mins (480s)
        sla_met = sum(1 for t in response_times if t <= 480)
        sla_percent = (sla_met / len(response_times) * 100) if response_times else 0.0
        
        yield {
            "time": current_time,
            "ambulances": ambulances,
            "risk_score": last_risk_score,
            "response_times": response_times,
            "avg_rt": avg_rt,
            "avg_rt_static": avg_rt_static,
            "sla_percent": sla_percent,
            "beta": current_beta,
            "total_incidents": total_incidents,
            "active_incidents": active_incidents, # Node IDs of incidents strictly at this tick
            "utilization": sum(1 for a in ambulances if not a.available) / max(1, len(ambulances)) * 100,
            "tracker": tracker,                   # AmbulanceTracker instance
            "positions": tracker.get_all_positions()  # {id: (lat, lon)} snapshot
        }

def run_simulation(G, ambulances, hospitals, base_demand, start_time_seconds, duration_seconds=3600*4, timestep=60):
    gen = run_simulation_generator(G, ambulances, hospitals, base_demand, start_time_seconds, duration_seconds, timestep)
    last_state = None
    for state in gen:
        last_state = state
        
    rt = last_state['response_times']
    if rt:
        return last_state['avg_rt'], max(rt), last_state['risk_score'], rt
    return 0, 0, 0, []
