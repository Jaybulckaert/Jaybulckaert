"""Minimal reader/writer for 3D Gaussian Splatting .ply files (binary little-endian,
the format written by Postshot / gsplat / Inria 3DGS / Brush). No dependencies besides numpy."""
import numpy as np

_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
          "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
          "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
          "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4"}


def read(path):
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError("not a PLY file")
        header, props, count, in_vertex = [], [], None, False
        while True:
            line = f.readline()
            if not line:
                raise ValueError("unterminated PLY header")
            line = line.decode("ascii").strip()
            header.append(line)
            parts = line.split()
            if line == "end_header":
                break
            if parts[0] == "format" and parts[1] != "binary_little_endian":
                raise ValueError(f"unsupported PLY format {parts[1]}; export binary little-endian")
            if parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    count = int(parts[2])
                elif count is not None:
                    raise ValueError("extra PLY elements after vertex are not supported")
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError("list properties not supported (not a 3DGS splat?)")
                props.append((parts[2], _TYPES[parts[1]]))
        data = np.fromfile(f, dtype=np.dtype(props), count=count)
    if len(data) != count:
        raise ValueError(f"file truncated: expected {count} splats, got {len(data)}")
    return data


def write(path, data):
    inv = {np.dtype(v).str: k for k, v in {"float": "<f4", "double": "<f8", "uchar": "u1",
                                            "char": "i1", "ushort": "<u2", "short": "<i2",
                                            "uint": "<u4", "int": "<i4"}.items()}
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {len(data)}"]
    for name in data.dtype.names:
        lines.append(f"property {inv[data.dtype[name].str]} {name}")
    lines.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(lines) + "\n").encode("ascii"))
        data.tofile(f)
