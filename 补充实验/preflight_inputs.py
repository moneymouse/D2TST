"""Read-only, standard-library-only inspection of configured numeric NPY files.

Works without NumPy or Torch. Object, structured, string and unrecognized
dtypes are recorded as unsupported; their payload is never deserialized.
Only the ten explicitly listed numeric inputs per city are opened. The only
write is the requested CSV, normally under this supplemental directory.
"""

import argparse
import ast
import configparser
import csv
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile


NUMERIC_INPUTS = (
    "d_path", "s_path", "ds_path", "outbreak_path", "risk_path",
    "adj_distance_path", "adj_neighbor_path", "adj_road_sim_path",
    "adj_crowd_sim_path", "festival_path",
)
FIELDS = (
    "time_utc", "city", "input", "path", "config_path", "status", "detail",
    "shape", "dtype", "fortran_order", "npy_version", "elements",
    "min", "max", "finite", "nonfinite", "nan", "positive_inf", "negative_inf",
    "negative", "zero", "filebytes", "sha256", "header_bytes",
    "expected_payload_bytes", "actual_payload_bytes", "payload_size_status",
    "expected_shape", "shape_status", "statistics_scope",
)
MAX_HEADER_BYTES = 1024 * 1024
CHUNK_BYTES = 1024 * 1024


class UnsupportedDtype(ValueError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_header(stream):
    if stream.read(6) != b"\x93NUMPY":
        raise ValueError("File does not have NPY magic")
    version_bytes = stream.read(2)
    if len(version_bytes) != 2:
        raise ValueError("Truncated NPY version")
    major, minor = version_bytes
    if major == 1:
        length_format, encoding = "<H", "latin1"
    elif major in (2, 3):
        length_format, encoding = "<I", "utf-8" if major == 3 else "latin1"
    else:
        raise ValueError("Unsupported NPY format version {}.{}".format(major, minor))
    length_bytes = stream.read(struct.calcsize(length_format))
    if len(length_bytes) != struct.calcsize(length_format):
        raise ValueError("Truncated NPY header length")
    length = struct.unpack(length_format, length_bytes)[0]
    if length > MAX_HEADER_BYTES:
        raise ValueError("NPY header exceeds the 1 MiB inspection limit")
    raw_header = stream.read(length)
    if len(raw_header) != length:
        raise ValueError("Truncated NPY header")
    header = ast.literal_eval(raw_header.decode(encoding).strip())
    if not isinstance(header, dict) or not {"descr", "fortran_order", "shape"}.issubset(header):
        raise ValueError("NPY header is not a valid metadata dictionary")
    shape = header["shape"]
    if not isinstance(shape, tuple) or any(type(size) is not int or size < 0 for size in shape):
        raise ValueError("NPY shape must be a tuple of nonnegative integer dimensions")
    if type(header["fortran_order"]) is not bool:
        raise ValueError("Invalid fortran_order in NPY header")
    return header, "{}.{}".format(major, minor), stream.tell()


def dtype_struct(descr):
    """Return a scalar Struct; no pickle support and no dtype evaluation."""
    if not isinstance(descr, str):
        raise UnsupportedDtype("Structured or non-string dtype descriptor is unsupported")
    match = re.fullmatch(r"([<>=|]?)([biuf])(\d+)", descr)
    if not match:
        raise UnsupportedDtype("Only scalar bool, integer and real floating dtypes are supported")
    endian, kind, size_text = match.groups()
    size = int(size_text)
    codes = {
        ("b", 1): "?",
        ("i", 1): "b", ("i", 2): "h", ("i", 4): "i", ("i", 8): "q",
        ("u", 1): "B", ("u", 2): "H", ("u", 4): "I", ("u", 8): "Q",
        ("f", 2): "e", ("f", 4): "f", ("f", 8): "d",
    }
    code = codes.get((kind, size))
    if code is None:
        raise UnsupportedDtype("Unsupported scalar dtype width: " + descr)
    if endian == "|" and size != 1:
        raise UnsupportedDtype("Byte-order-independent multibyte numeric dtype is unsupported")
    if endian in ("", "=", "|"):
        endian = "<" if sys.byteorder == "little" else ">"
    return struct.Struct(endian + code)


def shape_check(key, shape, days, nodes):
    if key == "ds_path":
        expected = (2, nodes, days)
        return str(expected), "pass" if shape == expected else "mismatch"
    if key in ("d_path", "s_path"):
        # The current loader reads these but trains from ds_path; permit either
        # matrix orientation while still checking both configured dimensions.
        expected = "{} or {}; separate matrix not used by current training".format((nodes, days), (days, nodes))
        return expected, "pass" if shape in ((nodes, days), (days, nodes)) else "mismatch"
    if key in ("outbreak_path", "risk_path"):
        expected = (nodes, days)
        return str(expected), "pass" if shape == expected else "mismatch"
    if key.startswith("adj_"):
        expected = (nodes, nodes)
        return str(expected), "pass" if shape == expected else "mismatch"
    if key == "festival_path":
        expected = "({}, F), F >= 7".format(days)
        return expected, "pass" if len(shape) == 2 and shape[0] == days and shape[1] >= 7 else "mismatch"
    return "unspecified", "not_checked"


def numeric_stats(stream, scalar, elements):
    finite = nonfinite = nan = positive_inf = negative_inf = negative = zero = 0
    minimum = maximum = None
    remaining = elements
    chunk_elements = max(1, CHUNK_BYTES // scalar.size)
    while remaining:
        count = min(remaining, chunk_elements)
        raw = stream.read(count * scalar.size)
        if len(raw) != count * scalar.size:
            raise ValueError("Numeric payload ended before the declared element count")
        for (value,) in scalar.iter_unpack(raw):
            if value < 0:
                negative += 1
            if value == 0:
                zero += 1
            if isinstance(value, float) and not math.isfinite(value):
                nonfinite += 1
                if math.isnan(value):
                    nan += 1
                elif value > 0:
                    positive_inf += 1
                else:
                    negative_inf += 1
                continue
            finite += 1
            minimum = value if minimum is None or value < minimum else minimum
            maximum = value if maximum is None or value > maximum else maximum
        remaining -= count
    return {
        "min": "" if minimum is None else minimum,
        "max": "" if maximum is None else maximum,
        "finite": finite, "nonfinite": nonfinite, "nan": nan,
        "positive_inf": positive_inf, "negative_inf": negative_inf,
        "negative": negative, "zero": zero,
        "statistics_scope": "min/max over finite values; negative includes negative infinity; all declared elements",
    }


def inspect_file(path, key, days, nodes, context):
    row = dict(context, input=key, path=str(path), status="pending", detail="")
    try:
        row["filebytes"] = path.stat().st_size
        row["sha256"] = sha256_file(path)
        with path.open("rb") as stream:
            header, version, payload_start = read_header(stream)
            shape = header["shape"]
            row.update(shape=str(shape), dtype=repr(header["descr"]),
                       fortran_order=header["fortran_order"], npy_version=version,
                       elements=math.prod(shape), header_bytes=payload_start)
            row["expected_shape"], row["shape_status"] = shape_check(key, shape, days, nodes)
            # Checking the descriptor happens before opening/decoding payload
            # values. Hashing bytes above never interprets any object payload.
            scalar = dtype_struct(header["descr"])
            expected_bytes = row["elements"] * scalar.size
            actual_bytes = row["filebytes"] - payload_start
            row.update(expected_payload_bytes=expected_bytes, actual_payload_bytes=actual_bytes,
                       payload_size_status="pass" if expected_bytes == actual_bytes else "mismatch")
            if actual_bytes != expected_bytes:
                raise ValueError("Payload bytes disagree with shape and dtype (expected {}, actual {})".format(expected_bytes, actual_bytes))
            row.update(numeric_stats(stream, scalar, row["elements"]))
            findings = []
            if row["shape_status"] == "mismatch":
                findings.append("Configured shape mismatch")
            if row["nonfinite"]:
                findings.append("Nonfinite values observed; no replacement or data edit performed")
            if key.startswith("adj_"):
                if row["negative"]:
                    findings.append("Negative graph weights observed; weighted-GAT requires nonnegative weights")
                if row["max"] == 0:
                    findings.append("Graph maximum is zero; source graph max normalization is undefined")
            row["status"] = "attention" if findings else "ok"
            row["detail"] = "; ".join(findings)
    except UnsupportedDtype as error:
        row.update(status="unsupported", detail=str(error))
    except (OSError, ValueError, SyntaxError, UnicodeError, struct.error, OverflowError) as error:
        row.update(status="error", detail="{}: {}".format(type(error).__name__, error))
    return row


def run(project_root):
    root = Path(project_root).expanduser().resolve()
    timestamp = datetime.now(timezone.utc).isoformat()
    rows = []
    for city, filename in (("SH", "data.conf"), ("ZZ", "data_zz.conf")):
        config_path = root / "config" / filename
        context = dict(time_utc=timestamp, city=city, config_path=str(config_path))
        config = configparser.ConfigParser()
        try:
            if not config.read(config_path, encoding="utf-8"):
                raise FileNotFoundError(config_path)
            days = config.getint("data", "total_seq_len")
            nodes = config.getint("data", "num_nodes")
            if days < 1 or nodes < 1:
                raise ValueError("Configured date and station counts must be positive")
        except (OSError, ValueError, configparser.Error) as error:
            rows.append(dict(context, input="config", status="error", detail=str(error)))
            continue
        for key in NUMERIC_INPUTS:
            try:
                configured = Path(config.get("file", key)).expanduser()
                path = configured if configured.is_absolute() else root / configured
            except configparser.Error as error:
                rows.append(dict(context, input=key, status="error", detail=str(error)))
                continue
            rows.append(inspect_file(path, key, days, nodes, context))
    return rows


def save_csv(destination, rows):
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent))
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "data_preflight.csv"))
    args = parser.parse_args(argv)
    rows = run(args.project_root)
    save_csv(args.output, rows)
    counts = {status: sum(row["status"] == status for row in rows) for status in ("ok", "attention", "unsupported", "error")}
    print("Numeric input inspection saved to {}: {}".format(Path(args.output).resolve(), counts), flush=True)
    # Exit nonzero only for unavailable/unreadable/unsupported inputs. Findings
    # such as NaNs are observations for the experiment runner, not data edits.
    return 1 if counts["error"] or counts["unsupported"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
