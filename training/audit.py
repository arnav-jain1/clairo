"""Verify shipped weights and audit self-play splits without training or playing games.

Run `python -m training.audit` from the checkout. Add `--data PATH` to check
PATH/{race,forecast}/games-000.npz through games-009.npz too. A shorter run
can pass the separation checks without reproducing the original board sets.

The unit of separation is a board, not a feature vector. Different boards can
have identical compressed inputs, especially before the first placement.
The original Clairo pretraining data is outside the scope of this audit.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import cppanatron as cpp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RECORD = Path(__file__).with_name("record.json")
STREAM_SIZE = 1_000_000_000
LABELS = {"race": 4, "forecast": 5}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _recorded_ids(shard):
    # Runs stop after a fixed number of steps. Unfinished games leave gaps.
    mask = int(shard["mask"], 16)
    _require(mask > 0 and mask.bit_count() == shard["boards"], "Invalid board mask")
    base = shard["stream"] * STREAM_SIZE
    return {base + i for i in range(mask.bit_length()) if mask & (1 << i)}


def _read_shard(path, labels):
    with np.load(path, allow_pickle=False) as data:
        _require({"x", "y", "board"} <= set(data.files), f"{path}: missing array")
        ids, x, y = data["board"], data["x"], data["y"]
        _require(ids.ndim == 1 and ids.size and ids.dtype.kind in "iu", f"{path}: invalid board IDs")
        _require(x.shape == (ids.size, 310), f"{path}: invalid feature dimensions")
        _require(y.shape == (ids.size, labels), f"{path}: invalid target dimensions")
        # Hash the ordered arrays, independent of ZIP timestamps and compression.
        digest = sha256()
        for array in (ids, x, y):
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(np.ascontiguousarray(array))
        return set(map(int, np.unique(ids))), ids.size, digest.hexdigest()


def _schedule(record):
    """Reserve every scheduled board, including batches absent from the sample."""
    scheduled, seats = set(), set()
    for panel in record["schedule"]:
        first, count = panel["first"], panel["boards"]
        seeds = range(first, first + count)
        _require(count > 0 and scheduled.isdisjoint(seeds), f"Overlapping schedule at {first}")
        scheduled.update(seeds)
        for offset, coverage in enumerate(panel.get("seats", [])):
            _require(offset < count and coverage in ("0", "1", "01"), f"Invalid seats at {first}")
            for seat in coverage:
                seats.add((panel["file"], panel["dataset"], panel["opponent"], first + offset, int(seat)))
    return scheduled, seats


def _pack(values):
    return bytes(255 if value is None else value for value in values)


def _archives(record, expected):
    """Check the exact recorded seat assignments, including seven unpaired boards."""
    layouts = {}
    for name, meta in record["archives"].items():
        raw = (ROOT / "some_benchmarks" / name).read_bytes().replace(b"\r\n", b"\n")
        _require(sha256(raw).hexdigest() == meta["sha256_lf"], f"{name}: SHA-256 mismatch")
        lines = raw.splitlines()
        _require(len(lines) == meta["games"], f"{name}: wrong game count")
        for line in lines:
            row = json.loads(line)
            seed = row["seed"]
            key = (name, row["dataset"], row["opponent"], seed, row["seat"])
            _require(key in expected, f"Unexpected or duplicate game {key}")
            expected.remove(key)
            land, ports = row["land"], row["ports"]
            _require(len(land) == 19 and len(ports) == 9, f"{name}: invalid map size")
            layout = _pack([r for r, _ in land] + ports + [n for _, n in land])
            _require(layouts.setdefault(seed, layout) == layout, f"Seat layouts differ at {seed}")
    _require(not expected, f"Missing {len(expected)} scheduled sample games")
    _require(len(set(layouts.values())) == len(layouts), "Repeated layout in sample")
    return layouts


def _layouts(seeds, archived, reference=None):
    """Check full layouts, not only seed equality. Only the map builder runs."""
    def tiles(seed):
        return cpp.CatanMap.build(cpp.MapType.BASE, seed, cpp.NumberPlacement.SPIRAL_RANDOM_CORNER).tiles

    template = tiles(0)
    land = sorted(k for k, tile in template.items() if tile.kind == cpp.TileKind.LAND)
    ports = sorted(k for k, tile in template.items() if tile.kind == cpp.TileKind.PORT)
    # A different C++ standard library may shuffle differently. Reserve both
    # the portable sample layouts and the local reconstructions in that case.
    seen = {layout: seed for seed, layout in archived.items()}
    digest = sha256()
    matched = 0
    for seed in sorted(seeds):
        board = tiles(seed)
        resources = [board[k].resource for k in land + ports]
        layout = _pack(r.value if r is not None else None for r in resources)
        layout += _pack(board[k].number for k in land)
        previous = seen.setdefault(layout, seed)
        _require(previous == seed, f"Same board layout for seeds {previous} and {seed}")
        matched += archived.get(seed) == layout
        digest.update(seed.to_bytes(8, "little") + layout)
    if matched == len(archived) and reference is not None:
        _require(digest.hexdigest() == reference, "Recorded board fingerprint mismatch")
    return matched


def _inspect(record, folders=None):
    _require(record["version"] == 1, "Unknown training record version")
    scheduled, seats = _schedule(record)
    game_count = len(seats)
    archived = _archives(record, seats)
    seen = set(scheduled)
    result = {"exact_match": True, "scheduled_boards": len(scheduled),
              "sample_boards": len(archived), "sample_games": game_count}
    for family, labels in LABELS.items():
        original = record["datasets"][family]
        totals = {part: Counter() for part in ("train", "validation", "test")}
        _require(len(original["shards"]) == 10, f"{family}: expected ten shards")
        for i, shard in enumerate(original["shards"]):
            split = "test" if i == 0 else "validation" if i == 9 else "train"
            _require(shard["stream"] == original["seed"] + i, f"{family}: wrong stream {i}")
            reference = _recorded_ids(shard)
            ids, rows = reference, shard["rows"]
            if folders is not None:
                path = folders[family] / f"games-{i:03d}.npz"
                ids, rows, digest = _read_shard(path, labels)
                result["exact_match"] &= (ids == reference and rows == shard["rows"]
                                          and digest == shard["arrays_sha256"])
            overlap = ids & seen
            if overlap:
                raise ValueError(f"{family} shard {i} overlaps another shard or match at {min(overlap)}")
            _require(all(seed // STREAM_SIZE == shard["stream"] for seed in ids),
                     f"{family} shard {i}: board ID outside its generator stream")
            seen.update(ids)
            totals[split].update(boards=len(ids), rows=rows)
        if folders is None:
            _require(totals == original["splits"], f"{family}: recorded totals differ")
        result[family] = {part: dict(counts) for part, counts in totals.items()}
    layout_hash = None
    if result["exact_match"]:
        encoded = b"".join(seed.to_bytes(8, "little") for seed in sorted(seen))
        _require(sha256(encoded).hexdigest() == record["board_ids_sha256"], "Board ID fingerprint mismatch")
        layout_hash = record["seeded_layout_sha256"]
    result["matching_sample_layouts"] = _layouts(seen, archived, layout_hash)
    return result


def check_splits(data: Path) -> dict:
    """Check all 20 generated shards against each other and the match schedule.

    Raises FileNotFoundError for missing shards and ValueError for overlap or
    invalid arrays. exact_match compares every board ID, input and target in
    the original row order. It does not compare trained weights.
    """
    record = json.loads(RECORD.read_bytes())
    return _inspect(record, {name: Path(data) / name for name in LABELS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Root of generated race/ and forecast/ shards")
    args = parser.parse_args()
    record = json.loads(RECORD.read_bytes())
    expected = {"ema_12000.pt", "ema_opener_12000.pt",
                "immunity_race.pt", "immunity_hand.pt", "immunity_forecast.pt"}
    _require(set(record["weights"]) == expected, "Unexpected weight inventory")
    for name, meta in record["weights"].items():
        path = ROOT / "weights" / name
        _require(sha256(path.read_bytes()).hexdigest() == meta["sha256"], f"{name}: SHA-256 mismatch")
    print(f"Verified {len(record['weights'])} weight files.")
    result = _inspect(record)
    print(f"Verified files and seats for {result['sample_games']} games on {result['sample_boards']} boards. "
          f"Reserved {result['scheduled_boards']} scheduled boards.")
    if result["matching_sample_layouts"] != result["sample_boards"]:
        print("Warning: this build shuffles differently. Recorded layouts and local layouts "
              "were checked for overlap, but the original layout fingerprint could not be verified.")
    else:
        print("All sample layouts and the original board fingerprint match.")
    if args.data is not None:
        result = check_splits(args.data)
        print("All generated board IDs, inputs and targets match the record." if result["exact_match"]
              else "Generated data differs from the original run. See training/README.md.")
    for family in LABELS:
        for part, counts in result[family].items():
            print(f"{family:8} {part:10} {counts['boards']:6,} boards {counts['rows']:9,} rows")
    print("No board seeds or layouts overlap across shards or scheduled matches.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Audit failed: {exc}") from exc
