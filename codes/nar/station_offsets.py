"""Horizontal offsets of the 15 stations in Abdelmeguid et al. (2023), Fig. 1a.

Coordinates are longitude, latitude (WGS84). Source for 13 stations:
https://earthquake.usgs.gov/product/shakemap/us6000jllz/us/1756921940993/download/stationlist.json
For 3141 use AFAD's Yayladagi Mw 6.4 preliminary report, Table 3.1:
https://deprem.afad.gov.tr/assets/pdf/Yaylada%C4%9F%C4%B1%20%28Hatay%29%20Depremi%20MW%206.4%20%C3%96n%20Degerlendirme%20Raporu.pdf
For 3125 use the AFAD coordinates in https://doi.org/10.1002/gdj3.70020.
Both rupture layers are from https://doi.org/10.5066/P985I7U2 (version 1.1).
"""

import json
from pathlib import Path
from statistics import median

from pyproj import Transformer
from shapely.geometry import MultiLineString, Point, shape
from shapely import transform

STATIONS = {
    "4615": (37.13803, 37.38676),
    "NAR": (37.15740, 37.39190),
    "4616": (36.83836, 37.37547),
    "2712": (36.73283, 37.18400),
    "2718": (36.62660, 37.00777),
    "3143": (36.557138, 36.848907),
    "3137": (36.48852, 36.69293),
    "3145": (36.40640, 36.64536),
    "3141": (36.2197, 36.3726),
    "3124": (36.17220, 36.23870),
    "3125": (36.13264, 36.23808),
    "3123": (36.15973, 36.21423),
    "3129": (36.13430, 36.19117),
    "3132": (36.17159, 36.20673),
    "3131": (36.16328, 36.19121),
}


def main():
    layers = []
    for filename in ("surface_rupture_lines_v1.1_202402.geojson", "simple_fault_v1.1_202402.geojson"):
        features = json.loads((Path(__file__).parent / "traces" / filename).read_text())["features"]
        lines = []
        for feature in features:
            if feature["properties"]["earthquake"] == 7.8:
                geometry = shape(feature["geometry"])
                lines.extend(geometry.geoms if geometry.geom_type == "MultiLineString" else [geometry])
        layers.append(MultiLineString(lines))
    print("Station  detailed_km  simplified_km  nearest_km")
    offsets = []
    for code, (lon, lat) in STATIONS.items():
        crs = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m"
        project = Transformer.from_crs(4326, crs, always_xy=True)
        detailed, simplified = (transform(layer, project.transform, interleaved=False).distance(Point(0, 0)) / 1000
                                for layer in layers)
        offset = min(detailed, simplified)
        offsets.append(offset)
        print(f"{code:7} {detailed:11.3f}  {simplified:13.3f}  {offset:10.3f}")
    print(f"{sum(d > 1 for d in offsets)} of {len(offsets)} exceed 1 km; median {median(offsets):.2f} km")


if __name__ == "__main__":
    main()
