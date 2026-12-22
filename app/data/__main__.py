"""Build every processed table for the current region: python -m app.data"""
from app.data import features, grid, osm

osm.main()
grid.main()
features.main()
