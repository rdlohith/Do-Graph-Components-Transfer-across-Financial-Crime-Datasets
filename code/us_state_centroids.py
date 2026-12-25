"""
Approximate geographic centroids (lat, lon) for US states/territories, used as a
coarse proxy for geo-anomaly computation on the D2 card dataset, which provides
Merchant State/City/Zip but no exact latitude/longitude. Values are standard
published state geographic-center approximations (public reference data).
"""

STATE_CENTROIDS = {
    'AL': (32.75, -86.75), 'AK': (64.20, -149.49), 'AZ': (34.27, -111.66),
    'AR': (34.75, -92.27), 'CA': (37.18, -119.47), 'CO': (38.99, -105.55),
    'CT': (41.62, -72.73), 'DE': (38.99, -75.51), 'FL': (28.63, -82.45),
    'GA': (32.65, -83.45), 'HI': (20.29, -156.37), 'ID': (44.35, -114.61),
    'IL': (40.03, -89.00), 'IN': (39.89, -86.27), 'IA': (42.07, -93.50),
    'KS': (38.48, -98.38), 'KY': (37.53, -85.30), 'LA': (31.05, -91.87),
    'ME': (45.37, -69.24), 'MD': (39.05, -76.64), 'MA': (42.26, -71.81),
    'MI': (44.35, -85.42), 'MN': (46.29, -94.31), 'MS': (32.75, -89.53),
    'MO': (38.46, -92.30), 'MT': (46.92, -110.45), 'NE': (41.54, -99.80),
    'NV': (39.33, -116.63), 'NH': (43.68, -71.58), 'NJ': (40.19, -74.67),
    'NM': (34.41, -106.11), 'NY': (42.95, -75.53), 'NC': (35.56, -79.39),
    'ND': (47.45, -100.47), 'OH': (40.29, -82.79), 'OK': (35.59, -97.49),
    'OR': (43.93, -120.56), 'PA': (40.87, -77.79), 'RI': (41.68, -71.51),
    'SC': (33.86, -80.90), 'SD': (44.44, -100.23), 'TN': (35.86, -86.35),
    'TX': (31.48, -99.33), 'UT': (39.30, -111.67), 'VT': (44.05, -72.71),
    'VA': (37.52, -78.85), 'WA': (47.38, -120.45), 'WV': (38.64, -80.62),
    'WI': (44.62, -89.99), 'WY': (42.99, -107.55), 'DC': (38.90, -77.03),
    'PR': (18.22, -66.59),
}

DEFAULT_CENTROID = (39.83, -98.58)  # geographic center of contiguous US, used for unknown/foreign/online


def lookup(state):
    if state is None or (isinstance(state, float)):
        return DEFAULT_CENTROID
    return STATE_CENTROIDS.get(str(state).strip().upper(), DEFAULT_CENTROID)
