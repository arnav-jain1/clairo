"""Generate Race/Hand and Forecast examples with the frozen Clairo policies.

Each lane plays consecutive games. Observations are from the mover's perspective.
The simulator also returns private information and outcomes in separate arrays
which are used only to build the labels after play.
"""
import argparse
import json
from pathlib import Path

import cppanatron as cpp
import numpy as np
import torch

from catanbot.immunity.forecasts import compress
from catanbot.immunity.runtime import _release, arrays


# Each family has its own seed and temperature. Shards 0, 3, 6 and 9 are greedy.
STREAMS = {"race": (714001, .48), "forecast": (829801, .32)}


class FrozenActor:
    """Run Clairo in FP32 on CPU or replay the original BF16 CUDA graphs."""

    def __init__(self, model):
        if model.oracle_dim:
            raise ValueError("Self-play requires public observations")
        self.model = model.eval()
        self.graphs = {}

    @torch.no_grad()
    def __call__(self, *inputs):
        if not inputs[0].is_cuda:
            return self.model(*inputs)[:2]
        n = len(inputs[0])
        size = max(16, 1 << (n - 1).bit_length())
        if size not in self.graphs:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                buffers = [x[:1].expand(size, *x.shape[1:]).clone() for x in inputs]
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    for _ in range(2):
                        self.model(*buffers)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        result = self.model(*buffers)[:2]
            self.graphs[size] = graph, buffers, result
        graph, buffers, result = self.graphs[size]
        for buf, x in zip(buffers, inputs):
            buf[:n].copy_(x)
        graph.replay()
        return result[0][:n], result[1][:n]


def race_targets(seat, ids, hidden, done, winner, turn, awards):
    """Win, future road and army holders (-1/0/+1), current rival VP cards."""
    steps, batch = seat.shape
    lane = np.arange(batch)
    labels = np.empty((steps, batch, 4), np.float16)
    labels[:, :, 3] = hidden
    end = np.full(batch, -1)
    last = np.full(batch, steps - 1)
    for i in range(steps - 1, -1, -1):
        end = np.where(done[i], winner[i], end)
        last = np.where(done[i], i, last)
        labels[i, :, 0] = np.where(end < 0, -1, seat[i] == end)
        # Look ahead ten turns, stopping at the last pre-move observation.
        # The original run capped the scan at 80 advances from the next row.
        ix = np.minimum(last, i + 1)
        for _ in range(80):
            advance = (ix < last) & (turn[ix, lane] < turn[i] + 10)
            if not advance.any():
                break
            ix += advance
        if (ids[ix, lane] != ids[i]).any():
            raise ValueError("Award label crosses a game boundary")
        same = seat[ix, lane] == seat[i]
        labels[i, :, 1:3] = np.where(same[:, None], awards[ix, lane], -awards[ix, lane])
    return labels


def forecast_targets(seat, ids, hidden, turn, points, done, winner, horizon=12):
    """Win, both point gains, finish class (0 ongoing, 1 loss, 2 win), rival VP.

    Measure gains at the first decision at least 12 turns ahead, or at the
    final observation before the winning action if the game finishes sooner.
    """
    steps, batch = seat.shape
    lane = np.arange(batch)
    # The mover already sees their own VP cards. Add the rival's only here.
    totals = points.astype(np.int32)
    totals[:, :, 1] += hidden.astype(np.int32)
    absolute = np.where(seat[:, :, None] == 0, totals, totals[:, :, ::-1])
    labels = np.full((steps, batch, 5), -1, np.int16)
    end = np.full(batch, -1)
    last = np.full(batch, -1)
    ix = np.full(batch, steps - 1)
    for i in range(steps - 1, -1, -1):
        end = np.where(done[i], winner[i], end)
        last = np.where(done[i], i, last)
        ix = np.where(done[i], i, ix)
        while True:
            earlier = (ix > i) & (turn[ix - 1, lane] >= turn[i] + horizon)
            if not earlier.any():
                break
            ix -= earlier
        valid = (end >= 0) & (last >= i)
        if (valid & (ids[ix, lane] != ids[i])).any():
            raise ValueError("Point label crosses a game boundary")
        gain = absolute[ix, lane] - absolute[i]
        relative = np.where(seat[i, :, None] == 0, gain, gain[:, ::-1])
        if (relative[valid] < 0).any():
            raise ValueError("Points from buildings and VP cards cannot decrease")
        won = end[valid] == seat[i, valid]
        soon = turn[last[valid], lane[valid]] - turn[i, valid] < horizon
        labels[i, valid, 0] = won
        labels[i, valid, 1:3] = relative[valid].clip(0, 4)
        labels[i, valid, 3] = np.where(soon, 1 + won, 0)
        labels[i, valid, 4] = hidden[i, valid]
    return labels


@torch.no_grad()
def collect(actor, opener, family, stream, temperature, batch, steps, threads, device):
    """Play one stream and keep every third decision from games with winners."""
    sim = cpp.FastSelfPlay(batch, seed=stream, threads=threads, observation=4)
    inputs = arrays(batch, pin=device == "cuda")
    players, glob, mask = inputs[3:]
    seat, ids, hidden, winner = np.zeros((4, steps, batch), np.int64)
    done = np.zeros((steps, batch), np.uint8)
    policy, turns, ended = np.zeros((3, batch), np.int64)
    margin, last = np.zeros(batch, np.float32), np.zeros(2 * batch, np.float32)
    turn = np.empty((steps, batch), np.int32)
    setup = np.empty((steps, batch), bool)
    awards = np.empty((steps, batch, 2), np.float32)
    points = np.empty((steps, batch, 2), np.int32)
    features = []
    for i in range(steps):
        sim.observe(*inputs, seat[i], policy, ids[i], hidden[i], margin)
        x = [torch.from_numpy(v).to(device, non_blocking=True) for v in inputs]
        x[-1] = x[-1].bool()
        logits, value = actor(*x)
        # The opener selects setup actions. Clairo's main net still scores them.
        setup[i] = glob[:, 7] > .5
        positions = np.flatnonzero(setup[i])
        if len(positions):
            ix = torch.as_tensor(positions, device=device)
            logits[ix] = opener(*(v.index_select(0, ix) for v in x))[0]
        if temperature:
            noise = torch.rand_like(logits, dtype=torch.float32).clamp_min(1e-12)
            logits = logits.float() - temperature * noise.log_().neg_().log_()
        obs = compress(*x[1:5])
        features.append(torch.cat((obs, value[:, None].float()), 1).half())
        actions = logits.argmax(1).cpu().numpy()
        if not mask[np.arange(batch), actions].all():
            raise ArithmeticError("Policy selected an illegal action")
        turn[i] = np.rint(100 * glob[:, 9])
        if family == "race":
            awards[i] = players[:, 0, 27:29] - players[:, 1, 27:29]
        else:
            scores = np.column_stack((players[:, 0, 22], players[:, 1, 21]))
            points[i] = np.rint(15 * scores - 2 * players[:, :, 27:29].sum(2))
        sim.step(actions, done[i], winner[i], last, turns, ended)
        if (done[i].astype(bool) & (ended != ids[i])).any():
            raise ValueError("Simulator returned a different game ID")

    keep = (np.arange(steps)[:, None] + np.arange(batch)) % 3 == 0
    if family == "race":
        y = race_targets(seat, ids, hidden, done, winner, turn, awards)
    else:
        y = forecast_targets(seat, ids, hidden, turn, points, done, winner)
        keep &= ~setup
    keep &= y[:, :, 0] >= 0
    if not keep.any():
        raise ValueError(f"No completed games in stream {stream}. Increase --steps.")
    x = torch.stack(features)[torch.from_numpy(keep).to(device)].cpu().numpy()
    return dict(x=x, y=y[keep], board=ids[keep])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path,
                        help="Parent of the new race/ and forecast/ directories")
    parser.add_argument("--family", choices=("race", "forecast", "both"), default="both",
                        help="Race and Hand share the race data (default: both)")
    parser.add_argument("--device", choices=("cuda", "cpu"),
                        default="cuda" if torch.cuda.is_available() else "cpu",
                        help="CUDA uses BF16 graphs, CPU uses FP32")
    parser.add_argument("--batch", type=int, default=1024, help="Parallel games per shard (1024)")
    parser.add_argument("--steps", type=int, default=512, help="Decisions per lane (512)")
    parser.add_argument("--threads", type=int, default=10, help="Simulator worker threads (10)")
    args = parser.parse_args()
    if min(args.batch, args.steps, args.threads) < 1:
        parser.error("Batch, steps and threads must be positive")
    families = tuple(STREAMS) if args.family == "both" else (args.family,)
    for family in families:
        if (args.out / family).exists():
            parser.error(f"{args.out / family} already exists. Choose a fresh output path.")

    torch.set_num_threads(1)
    model, _, opening_model = _release(args.device)
    actor, opener = FrozenActor(model), FrozenActor(opening_model)
    for family in families:
        seed, temperature = STREAMS[family]
        torch.manual_seed(seed)
        folder = args.out / family
        folder.mkdir(parents=True)
        with (folder / "metrics.jsonl").open("x", encoding="utf-8") as log:
            print(json.dumps(dict(family=family, seed=seed, batch=args.batch, steps=args.steps,
                                  threads=args.threads, device=args.device)), file=log, flush=True)
            for i in range(10):
                temp = 0. if i % 3 == 0 else temperature
                data = collect(actor, opener, family, seed + i, temp, args.batch, args.steps,
                               args.threads, args.device)
                path = folder / f"games-{i:03d}.npz"
                np.savez(folder / "tmp.npz", **data)
                (folder / "tmp.npz").replace(path)
                boards, rows = len(np.unique(data["board"])), len(data["x"])
                print(json.dumps(dict(stream=seed + i, temp=temp, boards=boards, rows=rows)),
                      file=log, flush=True)
                print(f"{path}  {boards} boards, {rows} decisions", flush=True)


if __name__ == "__main__":
    main()
