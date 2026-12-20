import math

from app.data.patches import PATCHES, contains


def test_six_patches_one_primary():
    assert len(PATCHES) == 6
    assert [p.name for p in PATCHES.values() if p.role == "primary"] == ["nilgiris"]


def test_centre_inside_box_and_zone_matches():
    for p in PATCHES.values():
        assert contains(p, *p.centre), p.name
        zone = int((p.centre[1] + 180) // 6) + 1
        assert p.epsg == (32600 if p.centre[0] >= 0 else 32700) + zone, p.name


def test_transfer_boxes_are_about_100_km():
    for p in PATCHES.values():
        if p.role != "transfer":
            continue
        s, n, w, e = p.box
        height = (n - s) * 111.195
        width = (e - w) * 111.195 * math.cos(math.radians(p.centre[0]))
        assert 95 < height < 105 and 95 < width < 105, p.name


def test_boxes_do_not_overlap():
    ps = list(PATCHES.values())
    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            assert a.box[1] < b.box[0] or b.box[1] < a.box[0] or a.box[3] < b.box[2] or b.box[3] < a.box[2]
