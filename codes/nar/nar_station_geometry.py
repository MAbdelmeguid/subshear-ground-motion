"""NAR distance to USGS v1.1 rupture traces, using published coordinates.

Station: Rosakis et al. (2025), doi:10.1038/s41561-025-01707-2, p.535.
Trace: Reitman et al. (2023), doi:10.5066/P985I7U2, v1.1 February 2024.
Distances are map measurements, not claims of metre-level field accuracy.
"""

import json
from pathlib import Path

from pyproj import CRS, Geod, Transformer
from scipy.optimize import minimize_scalar
from shapely.geometry import Point, shape
from shapely.ops import nearest_points, transform

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "traces"
STATION = (37.1574, 37.3919)  # Longitude, latitude (WGS84).


def projected_traces():
    local = CRS.from_proj4(f"+proj=aeqd +lat_0={STATION[1]} +lon_0={STATION[0]} +datum=WGS84 +units=m")
    forward = Transformer.from_crs(4326, local, always_xy=True)
    inverse = Transformer.from_crs(local, 4326, always_xy=True)
    datasets = {}
    for kind, filename in [
        ("detailed", "surface_rupture_lines_v1.1_202402.geojson"),
        ("simplified", "simple_fault_v1.1_202402.geojson"),
    ]:
        raw = json.loads((DATA / filename).read_text())
        datasets[kind] = [
            (i, feature, transform(forward.transform, shape(feature["geometry"])))
            for i, feature in enumerate(raw["features"])
        ]
    return datasets, inverse


def compute():
    datasets, inverse = projected_traces()
    origin = Point(0, 0)
    geod = Geod(ellps="WGS84")
    measurements = {}
    for kind, traces in datasets.items():
        index, feature, geometry = min(traces, key=lambda row: origin.distance(row[2]))
        nearest = nearest_points(origin, geometry)[1]
        lon, lat = inverse.transform(nearest.x, nearest.y)
        distance = origin.distance(geometry)
        # Independent minimization along geodesic segments of the winning feature.
        raw_geometry = shape(feature["geometry"])
        parts = list(raw_geometry.geoms) if hasattr(raw_geometry, "geoms") else [raw_geometry]
        geodesic_distances = []
        for part in parts:
            points = list(part.coords)
            for a, b in zip(points[:-1], points[1:]):
                azimuth, _, length = geod.inv(*a[:2], *b[:2])

                def separation(s):
                    x, y, _ = geod.fwd(*a[:2], azimuth, s)
                    return geod.inv(*STATION, x, y)[2]

                result = minimize_scalar(separation, bounds=(0, length), method="bounded")
                geodesic_distances.append(min(result.fun, separation(0), separation(length)))
        geodesic = min(geodesic_distances)
        assert abs(distance - geodesic) < 0.1
        measurements[kind] = {
            "distance_m": distance,
            "geodesic_crosscheck_m": geodesic,
            "feature_index": index,
            "feature_properties": feature["properties"],
            "nearest_longitude": lon,
            "nearest_latitude": lat,
        }
    payload = {
        "station": {
            "name": "TK:NAR",
            "longitude": STATION[0],
            "latitude": STATION[1],
            "source_doi": "10.1038/s41561-025-01707-2",
        },
        "trace_doi": "10.5066/P985I7U2",
        "trace_version": "1.1, February 2024",
        "method": "Shortest point-to-polyline distance in a WGS84 azimuthal-equidistant projection centred on NAR; checked by geodesic-segment minimization.",
        "accuracy": "USGS reports traces commonly within 15 m, but potentially up to 100 m, of their true locations. Rounded model offset is 600 m.",
        "measurements": measurements,
        "model_offset_m": 600.0,
    }
    (ROOT / "nar_station_geometry.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return payload


if __name__ == "__main__":
    compute()
