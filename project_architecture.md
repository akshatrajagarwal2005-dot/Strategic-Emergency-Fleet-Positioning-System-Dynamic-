# Dynamic Ambulance Repositioning AI

## Project Overview
The Dynamic Ambulance Repositioning System is an intelligent, simulation-based platform designed to drastically reduce emergency response times in urban environments (specifically modeled on Bangalore, India). 

Instead of keeping ambulances stationary at hospitals, this system dynamically dispatches and iteratively repositions idle fleets to high-risk hotspots based on historical data, real-time traffic, and predictive modeling.

---

## System Architecture

The project follows a modular architecture built primarily on Python, utilizing `osmnx` and `networkx` for spatial graph routing, and `streamlit` for the live dashboard.

```mermaid
graph TD
    UI[Streamlit Dashboard] --> Sim[Simulation Engine]
    Sim --> Track[Position Tracking]
    Sim --> Disp[Dispatch System]
    Sim --> Repo[Repositioning Optimizer]
    Sim --> RL[RL Auto-Tuner]
    
    Disp --> Graph[(OSMnx Map Graph)]
    Repo --> Graph
    Disp --> Dem[Demand Model]
    Repo --> Dem
```

### Core Modules
1. **`app.py` & `main.py`**: The entry points. `app.py` runs the interactive Streamlit UI, while `main.py` is for headless/console execution and visualization saving.
2. **`simulation.py`**: A time-stepped generator that drives the simulation loop, handling incident generation, triggering dispatch, invoking repositioning, and tracking static vs. dynamic performance baselines.
3. **`graph.py`**: Fetches the road network using OSMnx, imputes edge speeds, and provides dynamic edge-weight functions to simulate rush-hour traffic.
4. **`demand.py`**: Generates and maps historical accident data to graph nodes, applying spatial smoothing and dynamic time-of-day weighting to calculate $P(\text{incident})$ for any node.
5. **`ambulance.py` & `tracking.py`**: Manages the state of the fleet. `tracking.py` continuously translates graph Node IDs into real-world geographic coordinates (Latitude/Longitude).
6. **`dispatch.py`**: Evaluates available ambulances to handle an incident.
7. **`optimization.py`**: Handles periodic repositioning of idle ambulances and calculates the "Uncovered Risk Score" of the city map.
8. **`rl_agent.py`**: A Q-learning agent that optimizes dispatch parameters on the fly.

---

## Mathematical and Algorithmic Models

### 1. Incident Generation (Poisson Process)
Accidents do not happen deterministically. Finding an accident in a given time tick relies on a Poisson approximation.
- $P(\text{accident}) = \lambda \cdot \Delta t$
- If an accident occurs, the exact node $n$ is sampled from the spatial demand probability distribution $P_D(n)$.

### 2. Coverage-Aware Dispatch Model
When an accident occurs at node $d$, the system doesn't just blindly send the mathematically closest ambulance. It uses a **risk-penalty cost function**:

$$Cost(a, d) = T(L_a, d) + (\beta \times P_D(L_a))$$

Where:
* $T(L_a, d)$: Travel time from the ambulance's current location $L_a$ to the incident $d$.
* $P_D(L_a)$: The demand probability at the ambulance's origin.
* $\beta$: A scaling penalty parameter.

**Why?** If Ambulance 1 is 5 minutes away but sitting in a massive hotspot (high $P_D$), and Ambulance 2 is 6 minutes away but sitting in a low-risk suburban area, the system will dispatch Ambulance 2. It sacrifices 1 minute of response time to preserve central coverage.

### 3. Uncovered Risk Score (System Evaluation Metric)
To evaluate how "safe" the city is at any given moment, the system calculates the **Expected Response Time** across the top highest-risk nodes:

$$URS = \sum_{i=1}^N \left( P_D(n_i) \times \min_{a \in A_{avail}} T(L_a, n_i) \right)$$

Where $A_{avail}$ is the set of currently free ambulances. A lower URS means the fleet is perfectly positioned to rapidly respond to the most likely next accidents.

### 4. Greedy Graph-Based Repositioning Approach
Every 15 minutes, idle ambulances are relocated to minimize the Uncovered Risk Score. Because calculating exact optimal placements is NP-Hard for large graphs, the system uses a greedy heuristic:

1. **Identify Candidates**: Select the top 50 high-demand nodes.
2. **Score Candidates**: 
   $$Score(c) = (P_D(c) \times 1000) - Penalty(c)$$
   Where the Penalty relies on the inverse square distance to prevent clustering ambulances together:
   $$Penalty(c) = \sum_{x \in Chosen} \frac{1}{\text{dist}(c, x)^2 + \epsilon}$$
3. **Assign**: The idle ambulances are routed to the highest-scoring candidate locations using Dijkstra's algorithm.

### 5. Reinforcement Learning (Q-Learning) Auto-Tuning
The value of $\beta$ in the dispatch model determines how "stubborn" the system is about guarding hotspots. The optimal $\beta$ changes based on traffic and demand.
The `RLAgent` learns this dynamically:
- **State**: Normal Hours ($s=0$) vs Rush Hours ($s=1$)
- **Action**: Selecting $\beta \in \{50, 100, 500, 1000\}$
- **Reward**: $R = URS_{t-1} - URS_t$ (Positive reward if the action lowered the city's risk score).
- **Update Rule**:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha [R - Q(s, a)]$$
Using an Epsilon-Greedy policy, the system continuously adjusts its dispatch strategy over the simulation lifecycle.
