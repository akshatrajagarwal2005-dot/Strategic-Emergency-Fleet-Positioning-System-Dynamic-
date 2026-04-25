import random
import networkx as nx

class Ambulance:
    def __init__(self, amb_id, initial_location):
        self.id = amb_id
        self.location = initial_location
        self.available = True
        self.status = "AVAILABLE"
        
        # Current journey
        self.target_location = None
        self.accident_node = None
        self.hospital = None
        
        # Schedule sequence: list of (timestamp, node, status)
        self.schedule = []
        
        # Smooth position tracking
        self.interpolated_pos = None

    def assign_emergency_journey(self, G, start_time, path_to_acc, acc_service_duration, hospital, path_to_hosp, weight_func):
        """
        Assign complete journey: 
        Current -> Accident -> Hospital
        """
        self.available = False
        self.status = "ON_THE_WAY_TO_ACCIDENT"
        self.accident_node = path_to_acc[-1]
        self.hospital = hospital
        self.schedule = []
        
        current_time = start_time
        
        # 1. Travel to accident
        if len(path_to_acc) == 1:
            self.schedule.append((current_time, path_to_acc[0], "AT_ACCIDENT"))
        else:
            for i in range(len(path_to_acc) - 1):
                u, v = path_to_acc[i], path_to_acc[i+1]
                try:
                    data = G[u][v][0]
                except KeyError:
                    data = G[u][v]
                time_taken = weight_func(u, v, data)
                current_time += time_taken
                
                status = "AT_ACCIDENT" if (i == len(path_to_acc) - 2) else "ON_THE_WAY_TO_ACCIDENT"
                self.schedule.append((current_time, v, status))
                
        # 2. Service at accident
        current_time += acc_service_duration
        self.schedule.append((current_time, self.accident_node, "GOING_TO_HOSPITAL"))
        
        # 3. Travel to hospital
        if len(path_to_hosp) == 1:
            self.schedule.append((current_time, path_to_hosp[0], "AVAILABLE"))
        else:
            for i in range(len(path_to_hosp) - 1):
                u, v = path_to_hosp[i], path_to_hosp[i+1]
                try:
                    data = G[u][v][0]
                except KeyError:
                    data = G[u][v]
                time_taken = weight_func(u, v, data)
                current_time += time_taken
                
                status = "AVAILABLE" if (i == len(path_to_hosp) - 2) else "GOING_TO_HOSPITAL"
                self.schedule.append((current_time, v, status))

        print(f"[{self.id}] Assigned → Moving to Accident ({self.accident_node})")

    def assign_reposition(self, G, start_time, path_to_target, weight_func):
        """
        Assign repositioning journey: Current -> Target Node
        """
        self.available = False
        self.status = "REPOSITIONING"
        self.schedule = []
        
        current_time = start_time
        target = path_to_target[-1]
        
        if len(path_to_target) == 1:
            self.schedule.append((current_time, target, "AVAILABLE"))
        else:
            for i in range(len(path_to_target) - 1):
                u, v = path_to_target[i], path_to_target[i+1]
                try:
                    data = G[u][v][0]
                except KeyError:
                    data = G[u][v]
                time_taken = weight_func(u, v, data)
                current_time += time_taken
                
                status = "AVAILABLE" if (i == len(path_to_target) - 2) else "REPOSITIONING"
                self.schedule.append((current_time, v, status))
                
        print(f"[{self.id}] Repositioning to {target}")

    def update_state(self, current_time, G):
        """
        Called every tick to recalculate interpolated position and check states.
        """
        if self.available and not self.schedule:
            if not self.interpolated_pos:
                self.interpolated_pos = (G.nodes[self.location]['y'], G.nodes[self.location]['x'])
            return
            
        # Find exactly where we are in the schedule
        prev_waypoint = None
        next_waypoint = None
        
        for i, (w_time, w_node, w_status) in enumerate(self.schedule):
            if current_time <= w_time:
                next_waypoint = (w_time, w_node, w_status)
                if i > 0:
                    prev_waypoint = self.schedule[i-1]
                else:
                    prev_waypoint = (current_time, self.location, self.status) # Before first waypoint
                break
                
        if next_waypoint is None:
            # We reached the end of the schedule
            last_time, last_node, last_status = self.schedule[-1]
            if self.status != "AVAILABLE":
                self.status = "AVAILABLE"
                self.available = True
                self.location = last_node
                self.accident_node = None
                self.hospital = None
                self.target_location = None
                self.interpolated_pos = (G.nodes[last_node]['y'], G.nodes[last_node]['x'])
                self.schedule = []
                print(f"[{self.id}] Status → AVAILABLE")
            return
            
        # We are between prev_waypoint and next_waypoint
        p_time, p_node, p_status = prev_waypoint
        n_time, n_node, n_status = next_waypoint
        
        # State transitions based on what we just reached
        if self.status != p_status and p_status != "AVAILABLE":
            self.status = p_status
            if p_status == "AT_ACCIDENT":
                print(f"[{self.id}] Reached Accident")
            elif p_status == "GOING_TO_HOSPITAL":
                h_name = self.hospital.name if self.hospital else "Hospital"
                print(f"[{self.id}] Transporting to {h_name}")
            elif p_status == "AVAILABLE":
                self.available = True
                self.schedule = []
                print(f"[{self.id}] Status → AVAILABLE")
        
        self.location = p_node
        
        if p_node == n_node or p_time == n_time:
            self.interpolated_pos = (G.nodes[p_node]['y'], G.nodes[p_node]['x'])
        else:
            # Linear interpolation for smooth animation
            progress = (current_time - p_time) / (n_time - p_time)
            progress = max(0.0, min(1.0, progress))
            
            p_lat, p_lon = G.nodes[p_node]['y'], G.nodes[p_node]['x']
            n_lat, n_lon = G.nodes[n_node]['y'], G.nodes[n_node]['x']
            
            lat = p_lat + (n_lat - p_lat) * progress
            lon = p_lon + (n_lon - p_lon) * progress
            self.interpolated_pos = (lat, lon)

    def __repr__(self):
        return f"Ambulance({self.id}, loc={self.location}, status={self.status})"

def initialize_fleet(G, num_ambulances=10):
    nodes = list(G.nodes())
    start_nodes = random.sample(nodes, min(num_ambulances, len(nodes)))
    
    fleet = []
    for i, node in enumerate(start_nodes):
        fleet.append(Ambulance(f"A{i+1}", node))
        
    print(f"Initialized fleet of {len(fleet)} ambulances.")
    return fleet
