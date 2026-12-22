"""Pull roads and settlements for our box out of the OpenStreetMap extract."""
import osmium
import pandas as pd

from app.config import EAST, NORTH, OSM_ZONE, OUT, RAW, SOUTH, WEST

ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "track"}
PLACES = {"city", "town", "village", "hamlet"}


def inside(lat, lon):
    return SOUTH <= lat <= NORTH and WEST <= lon <= EAST


def main():
    roads, places = [], []
    fp = (osmium.FileProcessor(str(RAW / f"{OSM_ZONE}.osm.pbf"))
          .with_locations()
          .with_filter(osmium.filter.KeyFilter("highway", "place")))
    for o in fp:
        if o.is_node() and o.tags.get("place") in PLACES and inside(o.lat, o.lon):
            places.append((o.lat, o.lon, o.tags["place"], o.tags.get("name:en") or o.tags.get("name", "")))
        elif o.is_way() and o.tags.get("highway") in ROADS:
            for i, n in enumerate(o.nodes):
                if n.location.valid() and inside(n.lat, n.lon):
                    roads.append((o.id, i, n.lat, n.lon, o.tags["highway"]))
    if not roads or not places:
        raise RuntimeError(f"no roads or villages found: is {OSM_ZONE} the right extract for this box?")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(roads, columns=["way", "seq", "lat", "lon", "kind"]).to_parquet(OUT / "roads.parquet")
    pd.DataFrame(places, columns=["lat", "lon", "kind", "name"]).to_parquet(OUT / "places.parquet")
    print(len(roads), "road points,", len(places), "settlements")


if __name__ == "__main__":
    main()
