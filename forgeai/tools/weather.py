"""Keyless public Open-Meteo weather HTTP API tool."""

from __future__ import annotations

from typing import Any

import httpx


def run_open_meteo_weather(location: str, timeout: float = 8.0) -> dict[str, Any]:
    """Geocode location via Open-Meteo and fetch current weather."""
    loc = location.strip()
    if not loc:
        return {"tool": "open_meteo_weather", "ok": False, "error": "Location cannot be empty."}
    try:
        geo = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": loc, "count": 1, "language": "en", "format": "json"},
            timeout=timeout,
        )
        geo.raise_for_status()
        results = geo.json().get("results") or []
        if not results:
            return {"tool": "open_meteo_weather", "ok": False, "error": f"Location not found: {loc}"}
        place = results[0]
        lat, lon = place["latitude"], place["longitude"]

        weather = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,wind_speed_10m,weather_code",
            },
            timeout=timeout,
        )
        weather.raise_for_status()
        current = weather.json().get("current", {})
        return {
            "tool": "open_meteo_weather",
            "ok": True,
            "location": f"{place.get('name')}, {place.get('country', '')}".strip(", "),
            "latitude": lat,
            "longitude": lon,
            "temperature_c": current.get("temperature_2m"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "weather_code": current.get("weather_code"),
        }
    except Exception as exc:
        return {"tool": "open_meteo_weather", "ok": False, "location": loc, "error": str(exc)}
