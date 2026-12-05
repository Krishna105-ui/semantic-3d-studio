"""Check points.las against the ASPRS LAS 1.4 R15 spec with a parser independent of the writer (laspy).

    python tools/verify_las.py <job output dir>

Reads the public header block and VLRs with `struct` (offsets from the spec), then cross-checks point count,
bounds and classifications against the decoded points. For a GUI check: CloudCompare -> File > Open points.las
(classification and the "confidence" extra dimension appear as scalar fields).
"""
import json
import struct
import sys
from pathlib import Path

import laspy
import numpy as np

path = Path(sys.argv[1]) / "points.las"
raw = path.read_bytes()
h = {
    "signature": raw[0:4].decode(),
    "version": f"{raw[24]}.{raw[25]}",
    "header_size": struct.unpack_from("<H", raw, 94)[0],
    "offset_to_points": struct.unpack_from("<I", raw, 96)[0],
    "num_vlrs": struct.unpack_from("<I", raw, 100)[0],
    "point_format": raw[104] & 0x3F,
    "record_length": struct.unpack_from("<H", raw, 105)[0],
    "scale": struct.unpack_from("<3d", raw, 131),
    "offset": struct.unpack_from("<3d", raw, 155),
    "max_min": struct.unpack_from("<6d", raw, 179),  # max x, min x, max y, min y, max z, min z
    "num_points_64": struct.unpack_from("<Q", raw, 247)[0],
}
vlrs, pos = [], h["header_size"]
for _ in range(h["num_vlrs"]):
    user = raw[pos + 2:pos + 18].split(b"\0")[0].decode()
    rid, length = struct.unpack_from("<HH", raw, pos + 18)
    body = raw[pos + 54:pos + 54 + length]
    v = {"user_id": user, "record_id": rid, "length": length}
    if user == "LASF_Spec" and rid == 4:  # Extra Bytes descriptors, 192 bytes each
        v["extra_dims"] = [body[i + 4:i + 36].split(b"\0")[0].decode() for i in range(0, length, 192)]
    vlrs.append(v)
    pos += 54 + length

las = laspy.read(path)
xyz = np.stack([las.x, las.y, las.z], 1)
checks = {
    "signature LASF": h["signature"] == "LASF",
    "version 1.4": h["version"] == "1.4",
    "point format 7 (RGB, 8-bit classification)": h["point_format"] == 7,
    "record length = 36 + 1 extra byte": h["record_length"] == 37,
    "file size matches header": len(raw) >= h["offset_to_points"] + h["num_points_64"] * h["record_length"],
    "point count matches decoded points": h["num_points_64"] == len(las.points),
    "header bounds contain points": bool(np.all(xyz.max(0) <= np.array(h["max_min"][0::2]) + 1e-6)
                                         and np.all(xyz.min(0) >= np.array(h["max_min"][1::2]) - 1e-6)),
    "extra bytes VLR declares 'confidence'": any("confidence" in v.get("extra_dims", []) for v in vlrs),
    "classification values are map classes (0-19)": int(np.asarray(las.classification).max()) <= 19,
}
print(json.dumps({"header": {k: v for k, v in h.items() if k != "max_min"}, "vlrs": vlrs,
                  "classes_present": np.unique(np.asarray(las.classification)).tolist(), "checks": checks}, indent=1))
sys.exit(0 if all(checks.values()) else 1)
