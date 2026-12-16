"""Optional CUDA graph replay for Clairo neural search on NVIDIA GPUs."""
from __future__ import annotations

import copy

import numpy as np
import torch

from ..fast_search import _Buffers
from ..net import ADJ, FinalNet


_OBS = ("tiles", "nodes", "edges", "players", "glob")


def _autocast_copy(net):
    """Cache the same BF16 casts that autocast makes on every matrix multiply.

    Keep the original network in FP32 for Bot._network and opening search.
    Leave layer normalization and other non-matrix parameters in FP32.
    """
    net = copy.deepcopy(net)
    for layer in net.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.bfloat16()
    for name in ADJ:
        setattr(net, name, getattr(net, name).bfloat16())
    return net


class _Graphs:
    """Replay pinned CPU -> net -> pinned CPU on a private stream.

    No CUDA tensor allocated inside a graph lives beyond its own replay, so
    the graphs can share a scratch pool. Synchronize before using the result
    or overwriting the source for the next chunk.
    """

    @torch.inference_mode()
    def __init__(self, searcher, limit):
        self.s = searcher
        self.device = torch.device(searcher.device)
        self.actor, self.critic = searcher.actor, searcher.critic
        if getattr(self.actor, "bf16_ok", False) and getattr(self.critic, "bf16_ok", False):
            self.actor = _autocast_copy(self.actor)
            self.critic = self.actor if searcher.actor is searcher.critic else _autocast_copy(self.critic)
        self.stream = torch.cuda.Stream(device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.pool = None
        self.limit = min(limit, searcher.chunk)
        self.cache = {}
        self.inputs = _Buffers(searcher.spaces.size, searcher.cfg.observation, pin=True)
        self.inputs.ensure(self.limit)
        self.outputs = {
            True: torch.empty((self.limit, searcher.spaces.size), dtype=torch.float32, pin_memory=True),
            False: torch.empty(self.limit, dtype=torch.float32, pin_memory=True),
        }
        self.out_arrays = {key: t.numpy() for key, t in self.outputs.items()}
        self.oracle = bool(searcher.critic.oracle_dim)
        self.temperature = float(searcher.cfg.val_temp)
        if self.temperature <= 0:
            raise ValueError("val_temp must be positive")

    def _forward(self, policy, size):
        x = self.s._inputs(self.inputs, 0, size)
        if policy:
            mask = torch.from_numpy(self.inputs.mask[:size]).to(self.device, non_blocking=True).bool()
            with self.s._fast():
                logits = self.actor(**x, mask=mask)[0]
            y = torch.log_softmax(logits.float(), -1)
        else:
            if self.oracle:
                x["oracle"] = torch.from_numpy(self.inputs.oracle[:size]).to(self.device, non_blocking=True)
            with self.s._fast():
                y = 0.5 * (self.critic.value_only(**x).float() + 1.0)
                if self.temperature != 1.0:
                    y = torch.sigmoid(torch.logit(y.clamp(1e-6, 1 - 1e-6)) / self.temperature)
        self.outputs[policy][:size].copy_(y, non_blocking=True)

    @torch.inference_mode()
    def _capture(self, policy, size):
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            for _ in range(2):
                self._forward(policy, size)
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                self._forward(policy, size)
            self.pool = graph.pool()
            self.cache[policy, size] = graph
            return graph

    @torch.inference_mode()
    def _run(self, policy, n, on_chunk):
        source = self.s.p if policy else self.s.v
        keys = _OBS + (("mask",) if policy else ("oracle",) if self.oracle else ())
        output = self.out_arrays[policy]
        result = np.empty((n, *output.shape[1:]), dtype=np.float32)
        step = min(256, self.limit) if on_chunk is not None else self.limit
        with torch.cuda.stream(self.stream):
            for start in range(0, n, step):
                end = min(start + step, n)
                count = end - start
                size = 1 << (count - 1).bit_length()
                if size >= 128 and count <= 3 * size // 4:
                    size = 3 * size // 4
                size = min(self.limit, size)
                for key in keys:
                    getattr(self.inputs, key)[:count] = getattr(source, key)[start:end]
                graph = self.cache.get((policy, size)) or self._capture(policy, size)
                graph.replay()
                self.stream.synchronize()
                result[start:end] = output[:count]
                if on_chunk is not None:
                    on_chunk(end, n)
        return result

    def policy(self, n, *, _on_chunk=None):
        return self._run(True, n, _on_chunk)

    def value(self, n, *, _on_chunk=None):
        return self._run(False, n, _on_chunk)


def install(bot, *, max_batch=512):
    """Accelerate one CUDA Bot in place, returning the bot. CPU/instant are unchanged.

    Captures are lazy. Batches are padded independently to fixed sizes, so
    BF16 rounding can occasionally change close move rankings.
    """
    s = bot.searcher
    if s is None or torch.device(s.device).type != "cuda" or hasattr(s, "_graphs"):
        return bot
    if max_batch < 1:
        raise ValueError("max_batch must be positive")
    if type(s.actor) is not FinalNet or type(s.critic) is not FinalNet:
        raise TypeError("Clairo graphs require FinalNet actor and critic")
    if s.actor.training or s.critic.training:
        raise ValueError("Call eval() on both models before installing graphs")
    s._graphs = _Graphs(s, max_batch)
    s._policy, s._value = s._graphs.policy, s._graphs.value
    return bot
