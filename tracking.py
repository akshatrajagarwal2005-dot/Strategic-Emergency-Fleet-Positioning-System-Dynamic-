"""
tracking.py — Real-time Ambulance Position Tracking Module

Provides centralized position tracking for all ambulances in the fleet.
Positions are expressed as (latitude, longitude) derived from the underlying
road-network graph so they correspond to real geographic coordinates.

Key API:
    tracker = AmbulanceTracker(G, fleet)
    tracker.update_positions()                   # refresh from ambulance state
    tracker.get_ambulance_position(amb_id)        # → (lat, lon) or None
    tracker.get_all_positions()                   # → {id: (lat, lon), …}
    tracker.log_positions()                       # pretty-print to console
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple


class AmbulanceTracker:
    """
    Maintains a live lookup of every ambulance's geographic position.

    The tracker reads each Ambulance object's `location` (a graph node ID)
    and resolves it to (latitude, longitude) using the NetworkX graph ``G``.

    Usage:
        tracker = AmbulanceTracker(G, fleet)          # one-time init
        tracker.update_positions()                    # call each sim tick
        pos = tracker.get_ambulance_position(amb.id)  # (lat, lon) | None
    """

    def __init__(self, G, fleet: list):
        """
        Parameters
        ----------
        G : networkx.MultiDiGraph
            OSMnx road-network graph with 'x' (lon) and 'y' (lat) node attrs.
        fleet : list[Ambulance]
            The list of Ambulance objects to track.
        """
        self._graph = G
        self._fleet = fleet
        # Internal cache: amb_id → (lat, lon)
        self._positions: Dict[int, Tuple[float, float]] = {}
        # Perform an initial snapshot
        self.update_positions()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def update_positions(self) -> None:
        """
        Refresh cached positions from the fleet's current interpolated locations.
        Call this once per simulation tick — it is O(n) in fleet size.
        """
        for amb in self._fleet:
            if hasattr(amb, 'interpolated_pos') and amb.interpolated_pos is not None:
                self._positions[amb.id] = amb.interpolated_pos
            else:
                node = amb.location
                node_data = self._graph.nodes[node]
                lat = node_data['y']
                lon = node_data['x']
                self._positions[amb.id] = (lat, lon)

    def get_ambulance_position(self, ambulance_id: int) -> Optional[Tuple[float, float]]:
        """
        Return the current (latitude, longitude) of a single ambulance.

        Parameters
        ----------
        ambulance_id : int
            The unique ID of the ambulance.

        Returns
        -------
        (float, float) | None
            (lat, lon) if the ID is known, otherwise ``None``.
        """
        return self._positions.get(ambulance_id)

    def get_all_positions(self) -> Dict[int, Tuple[float, float]]:
        """
        Return a dict mapping every tracked ambulance ID to its (lat, lon).
        """
        return dict(self._positions)

    def get_position_table(self) -> List[dict]:
        """
        Return a list of dicts suitable for display / DataFrame conversion.

        Each entry:
            {"id": int, "latitude": float, "longitude": float,
             "available": bool, "target": node_id | None}
        """
        rows = []
        for amb in self._fleet:
            pos = self._positions.get(amb.id)
            rows.append({
                "Ambulance ID": f"{amb.id}",
                "Latitude": round(pos[0], 6) if pos else None,
                "Longitude": round(pos[1], 6) if pos else None,
                "Status": f"{(amb.status)}",
                "Target Node": amb.target_location,
            })
        return rows

    # ------------------------------------------------------------------
    # Console / Logging helpers
    # ------------------------------------------------------------------

    def log_positions(self, label: str = "") -> None:
        """
        Pretty-print every ambulance position to stdout.
        Useful for console-mode simulations & debugging.
        """
        header = f"--- Ambulance Positions {label}---"
        print(header)
        for amb in self._fleet:
            pos = self._positions.get(amb.id)
            if pos:
                print(f"  Ambulance {amb.id} → ({pos[0]:.6f}, {pos[1]:.6f})  [{amb.status}]")
            else:
                print(f"  Ambulance {amb.id} → position unknown")
        print("-" * len(header))


# ------------------------------------------------------------------
# Convenience standalone function (module-level)
# ------------------------------------------------------------------

def getAmbulancePosition(tracker: AmbulanceTracker, ambulance_id: int) -> Optional[Tuple[float, float]]:
    """
    Module-level convenience wrapper.

    Parameters
    ----------
    tracker : AmbulanceTracker
        An initialised tracker instance.
    ambulance_id : int
        The ID to look up.

    Returns
    -------
    (float, float) | None
        (latitude, longitude) of the ambulance, or None if not found.
    """
    return tracker.get_ambulance_position(ambulance_id)
