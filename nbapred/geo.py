"""Arena coordinates and UTC offsets (standard time) for travel / time-zone features."""
import math

ARENA = {  # abbr: (lat, lon, tz_offset_hours_standard)
    "ATL": (33.757, -84.396, -5), "BOS": (42.366, -71.062, -5), "BKN": (40.683, -73.976, -5),
    "CHA": (35.225, -80.839, -5), "CHI": (41.881, -87.674, -6), "CLE": (41.496, -81.688, -5),
    "DAL": (32.790, -96.810, -6), "DEN": (39.749, -105.008, -7), "DET": (42.341, -83.055, -5),
    "GSW": (37.768, -122.388, -8), "HOU": (29.751, -95.362, -6), "IND": (39.764, -86.156, -5),
    "LAC": (33.945, -118.343, -8), "LAL": (34.043, -118.267, -8), "MEM": (35.138, -90.051, -6),
    "MIA": (25.781, -80.188, -5), "MIL": (43.045, -87.917, -6), "MIN": (44.979, -93.276, -6),
    "NOP": (29.949, -90.082, -6), "NYK": (40.751, -73.994, -5), "OKC": (35.463, -97.515, -6),
    "ORL": (28.539, -81.384, -5), "PHI": (39.901, -75.172, -5), "PHX": (33.446, -112.071, -7),
    "POR": (45.532, -122.667, -8), "SAC": (38.580, -121.500, -8), "SAS": (29.427, -98.438, -6),
    "TOR": (43.643, -79.379, -5), "UTA": (40.768, -111.901, -7), "WAS": (38.898, -77.021, -5),
}
# neutral-site cities seen in schedule (NBA Cup Las Vegas, international games)
CITY = {"Las Vegas": (36.103, -115.178, -8), "Paris": (48.839, 2.379, 1), "Mexico City": (19.403, -99.096, -6),
        "Manchester": (53.488, -2.244, 0), "London": (51.508, -0.020, 0), "Berlin": (52.507, 13.444, 1)}


def km(a, b):
    (la1, lo1, *_), (la2, lo2, *_) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    d = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(d))


def location(home_abbr, neutral=False, city=None):
    if neutral and city in CITY:
        return CITY[city]
    return ARENA.get(home_abbr, (39.8, -98.6, -6))
