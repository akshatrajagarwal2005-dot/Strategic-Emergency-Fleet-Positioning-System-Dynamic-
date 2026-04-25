import streamlit as st
import pandas as pd
import numpy as np
import osmnx as ox
import time
from graph import load_city_graph, add_travel_times
from demand import generate_mock_accident_data, load_accident_data, map_accidents_to_nodes, get_demand_distribution
from ambulance import initialize_fleet
from hospital import initialize_hospitals
from simulation import run_simulation_generator
from tracking import AmbulanceTracker, getAmbulancePosition
import os

st.set_page_config(page_title="Ambulance Fleet AI", layout="wide", page_icon="🚑")
st.title("🚑 Dynamic Ambulance Repositioning AI (v3.0)")

@st.cache_resource
def setup_infrastructure():
    filepath = "data/bangalore_drive.graphml"
    if os.path.exists(filepath):
        G = ox.load_graphml(filepath)
    else:
        G = load_city_graph("Bangalore, India")
        G = add_travel_times(G)
        os.makedirs("data", exist_ok=True)
        ox.save_graphml(G, filepath)
    
    df = load_accident_data()
    if df is None:
        df = generate_mock_accident_data(G)
    df = map_accidents_to_nodes(G, df)
    base_demand = get_demand_distribution(G, df)
    
    # Pre-calculate hotspot dataframe
    sorted_nodes = sorted(base_demand.items(), key=lambda item: item[1], reverse=True)
    top_nodes = [node for node, prob in sorted_nodes[:100]]
    hotspot_data = []
    for node in top_nodes:
        hotspot_data.append({
            "lat": G.nodes[node]['y'],
            "lon": G.nodes[node]['x'],
            "type": "Demand Hotspot",
            "color": "#1E90FF",   # DodgerBlue — demand hotspot
            "size": 10
        })
        
    hospitals = initialize_hospitals(G, 5)
    
    return G, base_demand, pd.DataFrame(hotspot_data), hospitals

G, base_demand, df_hotspots, hospitals = setup_infrastructure()

# ── COLOUR CONSTANTS (single source of truth) ─────────────────────────
COLOR_HOTSPOT       = "#1E90FF"   # DodgerBlue   – demand hotspot
COLOR_AVAILABLE     = "#00CC44"   # Green         – idle ambulance
COLOR_EN_ROUTE      = "#FFA500"   # Orange        – moving to accident
COLOR_AT_ACCIDENT   = "#FF0000"   # Red           – on scene
COLOR_TO_HOSPITAL   = "#CC00CC"   # Purple        – patient transport
COLOR_REPOSITIONING = "#FFFFFF"   # White         – repositioning
COLOR_INCIDENT      = "#FF69B4"   # HotPink       – active incident
COLOR_HOSPITAL      = "#FFD700"   # Gold          – hospital

# Map Legend — matches colours above exactly
st.markdown("""
**Map Legend**:  
🔵 `Demand Hotspot` &nbsp;|&nbsp;
🟢 `Available Ambulance` &nbsp;|&nbsp;
🟠 `En Route to Accident` &nbsp;|&nbsp;
🔴 `At Accident` &nbsp;|&nbsp;
🟣 `Going to Hospital` &nbsp;|&nbsp;
⚪ `Repositioning` &nbsp;|&nbsp;
🌸 `Active Incident` &nbsp;|&nbsp;
🟡 `Hospital`
""")

# Dashboard Metrics Layout
col1, col2, col3, col4, col5 = st.columns(5)
metric_rt = col1.empty()
metric_sla = col2.empty()
metric_util = col3.empty()
metric_inc = col4.empty()
metric_beta = col5.empty()

# Map and Graphs layout
map_placeholder = st.empty()

st.markdown("### Live System History")
g_col1, g_col2, g_col3 = st.columns(3)
chart_rt = g_col1.empty()
chart_risk = g_col2.empty()
chart_beta = g_col3.empty()

# Position Tracking Panel
st.markdown("### 📍 Real-Time Ambulance Position Tracking")
position_table = st.empty()

# Sidebar Setup
st.sidebar.header("🎛️ Simulation Controls")

# ── Hospital Debug Panel ──────────────────────────────────────────────
with st.sidebar.expander("🏥 Hospital Locations (debug)", expanded=False):
    for h in hospitals:
        h_lat = round(G.nodes[h.location]['y'], 4)
        h_lon = round(G.nodes[h.location]['x'], 4)
        st.write(f"**{h.id}** {h.name}: ({h_lat}, {h_lon})")

num_ambulances = st.sidebar.slider("Fleet Size", 5, 50, 20)
sim_duration = st.sidebar.slider("Simulation Duration (Hours)", 1, 8, 2)
start_hour = st.sidebar.slider("Start Time of Day", 0, 23, 8, help="8-10 AM and 5-8 PM are rush hours")
traffic_override = st.sidebar.slider("Traffic Level Multiplier", 0.5, 3.0, 1.0, 0.1)

use_rl = st.sidebar.checkbox("Use RL Auto-Tuning (Beta)", value=True)
manual_beta = None
if not use_rl:
    manual_beta = st.sidebar.slider("Manual Beta Offset", 0, 2000, 500, 50)

if st.sidebar.button("▶️ Start Simulation", type="primary"):
    start_time_seconds = start_hour * 3600
    ambulances = initialize_fleet(G, num_ambulances)
    gen = run_simulation_generator(
        G, ambulances, hospitals, base_demand, start_time_seconds, 
        duration_seconds=sim_duration * 3600, timestep=15,
        traffic_multiplier=traffic_override, manual_beta=manual_beta
    )
    
    # History queues for charts
    history_rt_dyn = []
    history_rt_sta = []
    history_risk = []
    history_beta = []
    
    for state in gen:
        # Unpack state
        current_time = state['time']
        ambs = state['ambulances']
        risk = state['risk_score']
        avg_rt = state['avg_rt']
        avg_rt_static = state['avg_rt_static']
        sla_pct = state['sla_percent']
        total_inc = state['total_incidents']
        active_inc_nodes = state['active_incidents']
        utilization = state['utilization']
        beta = state['beta']
        
        # Format Time
        hour = int((current_time / 3600) % 24)
        minute = int((current_time % 3600) // 60)
        
        # --- Metrics Update ---
        rt_diff = avg_rt - avg_rt_static if avg_rt_static > 0 else 0
        pct_imp = (abs(rt_diff) / avg_rt_static * 100) if avg_rt_static > 0 else 0
        arrow = "⬇️" if rt_diff < 0 else "⬆️"
        
        metric_rt.metric(
            "Avg Response Time (vs Static)", 
            f"{avg_rt:.0f}s", 
            f"{rt_diff:.0f}s ({pct_imp:.1f}% imp)" if rt_diff != 0 else None,
            delta_color="inverse"
        )
        
        # SLA & Util
        metric_sla.metric("SLA (<8 min)", f"{sla_pct:.1f}%")
        metric_util.metric("Fleet Utilization", f"{utilization:.1f}%")
        metric_inc.metric("Active / Total Incidents", f"{len(active_inc_nodes)} / {total_inc}")
        metric_beta.metric("Dispatch Penalty (β)", f"{beta:.0f}" if use_rl else f"{beta:.0f} (Manual)")
        
        # --- Chart Updates ---
        history_rt_dyn.append(avg_rt)
        history_rt_sta.append(avg_rt_static)
        history_risk.append(risk)
        history_beta.append(beta)
        
        # Display charts tracking the arrays
        df_rt = pd.DataFrame({"Dynamic RT": history_rt_dyn, "Static RT": history_rt_sta})
        chart_rt.line_chart(df_rt)
        chart_risk.line_chart(pd.DataFrame({"Uncovered Risk": history_risk}))
        chart_beta.line_chart(pd.DataFrame({"Beta": history_beta}))
        
        # --- Map Updates ---
        map_data = []
        
        # 1. Hospitals — Gold, large markers so they're always visible
        for h in hospitals:
            h_lat = G.nodes[h.location]['y']
            h_lon = G.nodes[h.location]['x']
            map_data.append({
                "lat": h_lat,
                "lon": h_lon,
                "type": f"🏥 {h.name}",
                "color": COLOR_HOSPITAL,   # Gold
                "size": 200
            })
            
        tracker = state.get('tracker')
        # 2. Ambulances — colour keyed to STATUS
        STATUS_COLOR = {
            "AVAILABLE":              COLOR_AVAILABLE,     # Green
            "ON_THE_WAY_TO_ACCIDENT": COLOR_EN_ROUTE,      # Orange
            "AT_ACCIDENT":            COLOR_AT_ACCIDENT,   # Red
            "GOING_TO_HOSPITAL":      COLOR_TO_HOSPITAL,   # Purple
            "REPOSITIONING":          COLOR_REPOSITIONING, # Cyan
        }
        if tracker:
            for a in ambs:
                pos = tracker.get_ambulance_position(a.id)
                if pos:
                    color = STATUS_COLOR.get(a.status, COLOR_REPOSITIONING)
                    map_data.append({
                        "lat": pos[0],
                        "lon": pos[1],
                        "type": f"🚑 {a.id} [{a.status}]",
                        "color": color,
                        "size": 80
                    })
            
        # 3. Active incidents — HotPink
        for inc_node in active_inc_nodes:
            map_data.append({
                "lat": G.nodes[inc_node]['y'],
                "lon": G.nodes[inc_node]['x'],
                "type": "🌸 Accident",
                "color": COLOR_INCIDENT,   # HotPink
                "size": 100
            })
            
        df_entities = pd.DataFrame(map_data)
        if not df_entities.empty:
            df_map = pd.concat([df_hotspots, df_entities], ignore_index=True)
        else:
            df_map = df_hotspots
            
        map_placeholder.map(df_map, latitude="lat", longitude="lon", color="color", size="size")

        # --- Position Tracking Table ---
        if tracker:
            pos_rows = tracker.get_position_table()
            # Enhance table with the new explicit status
            for idx, r in enumerate(pos_rows):
                r['Status'] = ambs[idx].status
            
            df_positions = pd.DataFrame(pos_rows)
            position_table.dataframe(
                df_positions,
                use_container_width=True,
                hide_index=True
            )
        
        # Short UI sleep
        time.sleep(0.01)

    st.success(f"Simulation Complete at Day Time {hour:02d}:{minute:02d}!")
    
st.sidebar.markdown("---")
st.sidebar.info("The RL auto-tuning adjusts Beta against uncovered risk factors over time periods.")
