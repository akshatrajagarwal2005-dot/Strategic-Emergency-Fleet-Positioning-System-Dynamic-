# Dynamic Ambulance Repositioning AI

## Project Overview
The Dynamic Ambulance Repositioning System is an intelligent, simulation-based platform designed to drastically reduce emergency response times in urban environments (specifically modeled on Bangalore, India). 

Instead of keeping ambulances stationary at hospitals, this system dynamically dispatches and iteratively repositions idle fleets to high-risk hotspots based on historical data, real-time traffic, and predictive modeling.

## System Architecture

The project follows a modular architecture built primarily on Python, utilizing `osmnx` and `networkx` for spatial graph routing, and `streamlit` for the live dashboard.

### Core Modules
* **`app.py` & `main.py`**: The entry points. `app.py` runs the interactive Streamlit UI, while `main.py` is for headless/console execution and visualization saving.
* **`simulation.py`**: A time-stepped generator that drives the simulation loop, handling incident generation, triggering dispatch, invoking repositioning, and tracking static vs. dynamic performance baselines.
* **`graph.py`**: Fetches the road network using OSMnx, imputes edge speeds, and provides dynamic edge-weight functions to simulate rush-hour traffic.
* **`demand.py`**: Generates and maps historical accident data to graph nodes, applying spatial smoothing and dynamic time-of-day weighting.
* **`ambulance.py` & `tracking.py`**: Manages the state of the fleet and translates Node IDs into geographic coordinates.
* **`dispatch.py`**: Evaluates available ambulances to handle an incident based on an optimal risk-penalty cost function.
* **`optimization.py`**: Handles periodic greedy graph-based repositioning of idle ambulances to minimize the "Uncovered Risk Score" across map hotspots.
* **`rl_agent.py`**: A Q-learning agent that optimizes dispatch parameters iteratively on the fly based on traffic and changing demand.

---

## 🚀 How to Run the Project

### Prerequisites
Make sure you have Python 3.8 or above installed on your system. It is highly recommended to use a virtual environment (like `venv` or `conda`) to manage dependencies securely.

### 1. Set Workspace Directory
Open your terminal (PowerShell, Command Prompt, or Anaconda Prompt) and navigate to the root directory of the application:
```bash
cd "path/to/Ambulance_System"
```

### 2. Set Up the Environment
Create and activate a virtual environment (optional but recommended):
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On Mac/Linux
source venv/bin/activate
```

### 3. Install Required Dependencies
Install the required analytical and mapping packages listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

*Note: Since the system has a web interface, `streamlit` is required. If it's not present in your local environment, ensure you install it as well:*
```bash
pip install streamlit
```

### 4. Running the Interactive Dashboard
To launch the live monitoring, tracking, and analytics UI locally, use the Streamlit executable:
```bash
streamlit run app.py
```
This will automatically launch the Streamlit development server, and a new tab should open in your default browser (usually at `http://localhost:8501`) displaying the dashboard.

### 5. Running the Simulation in Headless Mode
To run the raw backend simulation logic for generating logs or assessing system performance without the UI layer, run:
```bash
python main.py
```
