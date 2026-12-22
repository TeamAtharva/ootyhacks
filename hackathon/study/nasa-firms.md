# NASA FIRMS data

- Satellite fire detections from MODIS (about 1 km) and VIIRS (about 375 m), with time, position, confidence and fire radiative power.
- A free MAP_KEY gives API access by area and date; each request is limited, so download in chunks and cache.
- A point is a heat anomaly at overpass time, not a fire outline. Clouds, smoke and timing cause misses; other heat sources cause false hits.

**Summary:** FIRMS is our record of where fire was seen. It does not tell us where fire was absent, so non-fire samples must be built with care.
