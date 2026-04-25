import random

class Hospital:
    def __init__(self, h_id, name, location_node):
        self.id = h_id
        self.name = name
        self.location = location_node

def initialize_hospitals(G, num_hospitals=5):
    """
    Initializes hospitals randomly across the city nodes.
    """
    nodes = list(G.nodes())
    start_nodes = random.sample(nodes, min(num_hospitals, len(nodes)))
    
    hospitals = []
    for i, node in enumerate(start_nodes):
        hospitals.append(Hospital(h_id=f"H{i+1}", name=f"Hospital {i+1}", location_node=node))
        
    print(f"Initialized {len(hospitals)} hospitals.")
    return hospitals
