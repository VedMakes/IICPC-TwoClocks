"""Competition adapter. Single-request arithmetic, chunked prefill and C12 ANY."""
from collections import deque
from math import ceil, sqrt
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import torch
from transformers import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, create_causal_mask

CHUNK = 128
CAPACITY = 768 + 64
# Qualified (past length, real chunk width) pairs from C12.
WIDE = frozenset(
    {(p, w) for p in range(0, 768, CHUNK) for w in (1, 127, 128)}
    | {(0, 64), (128, 64), (0, 32), (128, 32), (640, 32)}
)


def cache_copy(cache):
    return tuple((layer.keys.clone(), layer.values.clone()) for layer in cache.layers)


def restore(model, snapshot):
    cache = DynamicCache(config=model.config)
    for i, (k, v) in enumerate(snapshot):
        cache.update(k.clone(), v.clone(), i)
    return cache


def project(attention, hidden, rotary):
    shape = (*hidden.shape[:-1], -1, attention.head_dim)
    q, k, v = (op(hidden).view(shape).transpose(1, 2)
               for op in (attention.q_proj, attention.k_proj, attention.v_proj))
    q, k = apply_rotary_pos_emb(q, k, *rotary)
    return q, k, v


def native_attention(module, q, k, v, mask=None):
    return sdpa_attention_forward(
        module, q, k, v, mask, dropout=0., scaling=module.scaling,
        is_causal=mask is None and q.shape[2] > 1
    )[0]


class Capture:
    """Keep captures and static scratch space private to each engine."""

    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device) if device.type == 'cuda' else None

    def __call__(self, fn):
        if self.stream is None:
            # Simulate fixed graph output addresses for CPU regression tests.
            static = torch.utils._pytree.tree_map(torch.clone, fn())

            def replay_cpu():
                torch.utils._pytree.tree_map(lambda dst, src: dst.copy_(src), static, fn())
                return static

            return replay_cpu

        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            static = fn()

        def replay():
            graph.replay()
            return static

        return replay


class Wide:
    """One captured chain per width. Attention operates on the true history."""

    def __init__(self, model, width, capture):
        self.model = model
        core = model.model
        self.hidden = torch.zeros((1, width, model.config.hidden_size),
                                  device=model.device, dtype=model.dtype)
        positions = torch.arange(width, device=model.device)[None, :]
        self.rotary = tuple(torch.zeros_like(t) for t in core.rotary_emb(self.hidden, positions))
        self.buffers, self.packets = [], []

        def before(i, h):
            layer = core.layers[i]
            return (h, *project(layer.self_attn, layer.input_layernorm(h), self.rotary))

        self.runs = [capture(lambda: before(0, self.hidden))]
        packet = self.runs[0]()
        for i, layer in enumerate(core.layers):
            buf = torch.zeros_like(self.hidden)
            self.buffers.append(buf)
            # The next graph takes pointers into its predecessor's output.
            self.packets.append(packet)

            def body(layer=layer, i=i, packet=packet, buf=buf):
                h = packet[0] + layer.self_attn.o_proj(buf)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                return before(i + 1, h) if i + 1 < len(core.layers) else h

            self.runs.append(capture(body))
            packet = self.runs[-1]()

    def chunks(self, ids, cache, terminal, pause):
        core = self.model.model
        h = core.embed_tokens(ids)
        pos = (torch.arange(ids.shape[1], device=ids.device) + cache.get_seq_length())[None, :]
        # Construct the mask outside capture to retain the reference dispatch.
        mask = create_causal_mask(config=core.config, inputs_embeds=h, attention_mask=None,
                                  past_key_values=cache, position_ids=pos)
        rot = core.rotary_emb(h, pos)
        self.hidden.copy_(h)
        for dst, src in zip(self.rotary, rot):
            dst.copy_(src)
        packet = self.runs[0]()
        for i, layer in enumerate(core.layers):
            if pause and i == len(core.layers) // 2:
                yield None
            q, k, v = packet[1:]
            # DynamicCache may retain the first chunk by reference.
            k, v = cache.update(k.clone(), v.clone(), i)
            y = native_attention(layer.self_attn, q, k, v, mask)
            self.buffers[i].copy_(y.reshape_as(h))
            packet = self.runs[i + 1]()
        # Preserve the full terminal matrix geometry even for a single next ID.
        yield self.model.lm_head(core.norm(packet))[:, -1, :] if terminal else None


def prepare_kv(k, v, factor):
    return torch.stack((k[0].float() * factor, v[0].float())).unsqueeze(2)


class Expanded:
    """Private FP32 prepared history. Only the visible prefix enters BMM."""

    def __init__(self, cache, factor, heads):
        self.length = cache.get_seq_length()
        source = cache.layers[0].keys
        groups, dim = source.shape[1], source.shape[-1]
        self.data = torch.empty((len(cache.layers), 2, heads, CAPACITY, dim),
                                device=source.device, dtype=torch.float32)
        self.dest = []
        for i, layer in enumerate(cache.layers):
            view = self.data[i].view(2, groups, heads // groups, CAPACITY, dim)
            view[:, :, :, :self.length].copy_(prepare_kv(layer.keys, layer.values, factor))
            self.dest.append(view)

    def attend(self, i, query, update):
        self.dest[i].narrow(3, self.length, 1).copy_(update)
        end = self.length + 1
        k, v = self.data[i].unbind(0)
        scores = torch.bmm(query, k[:, :end].transpose(1, 2))
        return torch.bmm(torch.softmax(scores, dim=-1), v[:, :end])


class Decoder:
    """Projection graphs end before attention. The two variants share boundaries."""

    def __init__(self, model, capture, expanded):
        self.model = model
        self.expanded = expanded
        core = model.model
        self.factor = sqrt(core.layers[0].self_attn.scaling)
        self.meta = torch.tensor([17, 128], device=model.device)
        self.buffers, self.packets = [], []

        def before(i, h, rot):
            layer = core.layers[i]
            q, k, v = project(layer.self_attn, layer.input_layernorm(h), rot)
            packet = (h, *rot, q, k, v)
            if expanded:
                return (*packet, q[0].float() * self.factor, prepare_kv(k, v, self.factor))
            return packet

        def begin():
            h = core.embed_tokens(self.meta[:1].view(1, 1))
            return before(0, h, core.rotary_emb(h, self.meta[1:].view(1, 1)))

        self.runs = [capture(begin)]
        packet = self.runs[0]()
        for i, layer in enumerate(core.layers):
            self.packets.append(packet)
            buf = torch.zeros_like(packet[0])
            self.buffers.append(buf)

            def body(layer=layer, i=i, packet=packet, buf=buf):
                h = packet[0] + layer.self_attn.o_proj(buf)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                if i + 1 < len(core.layers):
                    return before(i + 1, h, packet[1:3])
                return model.lm_head(core.norm(h))[:, -1, :]

            self.runs.append(capture(body))
            packet = self.runs[-1]()

    def decode(self, req):
        if self.expanded:
            if req.sent == 1:
                req.cache = Expanded(req.cache, self.factor, self.model.config.num_attention_heads)
            assert req.cache.length == req.pos < CAPACITY
        self.meta.copy_(torch.tensor([req.last, req.pos], device=self.model.device))
        packet = self.runs[0]()
        for i, layer in enumerate(self.model.model.layers):
            if self.expanded:
                y = req.cache.attend(i, *packet[6:8])
            else:
                q, k, v = packet[3:6]
                k, v = req.cache.update(k, v, i)
                y = native_attention(layer.self_attn, q, k, v)
            self.buffers[i].copy_(y.reshape(1, 1, -1))
            packet = self.runs[i + 1]()
        if self.expanded:
            req.cache.length += 1
        return packet

class Runtime:
    def __init__(self, model, expanded):
        self.model = model
        capture = Capture(model.device)
        self.wide = {n: Wide(model, n, capture) for n in (32, 1, 64, 127, 128)}
        self.decoder = Decoder(model, capture, expanded)
        if model.device.type == 'cuda':
            torch.cuda.synchronize()

    def chunk(self, ids, cache, start, terminal, pause=False):
        width = ids.shape[1]
        if (start, width) in WIDE:
            return self.wide[width].chunks(ids, cache, terminal, pause)
        # Unqualified tail widths run the reference model with no padding.
        assert terminal and not pause
        z = self.model(input_ids=ids, past_key_values=cache, use_cache=True).logits
        return iter((z[:, -1, :],))


# Only scalar synthetic timing priors survive factory calls. No graphs, prompt
# tensors, cache views, queue entries or measurements of actual requests persist.
_PRIORS = WeakKeyDictionary()


def calibrate(runtime):
    model = runtime.model
    if model in _PRIORS:
        return _PRIORS[model]
    if model.device.type != 'cuda':
        return (20., 32., 4., {})
    sync = torch.cuda.synchronize
    decoder = runtime.decoder if not runtime.decoder.expanded else Decoder(model, Capture(model.device), False)

    def sample(n, seed):
        gen = torch.Generator().manual_seed(seed)
        return torch.randint(17, 100000, (1, n), generator=gen).to(model.device)

    def history(ids):
        cache = DynamicCache(config=model.config)
        z = None
        if ids.shape[1]:
            for x in ids.split(CHUNK, dim=1):
                z = model(input_ids=x, past_key_values=cache, use_cache=True).logits[:, -1, :]
        return cache, z

    decode, hits, costs = [], [], {}
    for n in (1, 32, 127, 128, 257, 768):
        cache, z = history(sample(n, 843))
        req = SimpleNamespace(cache=cache)
        for j in range(6):
            req.last, req.pos = int(z.argmax()), n + j
            sync()
            t = perf_counter()
            z = decoder.decode(req)
            int(z.argmax())
            sync()
            if j:
                decode.append(1000 * (perf_counter() - t))

    for start in range(0, 768, CHUNK):
        for n in (1, 31, 32, 63, 64, 65, 127, 128):
            ids = sample(start + n, 239 + start + n)
            prior = cache_copy(history(ids[:, :start])[0]) if start else ()
            x = ids[:, start:]
            for terminal in ((False, True) if n == CHUNK and start < 640 else (True,)):
                trials = []
                for j in range(6):
                    cache = restore(model, prior)
                    sync()
                    t = perf_counter()
                    z = next(runtime.chunk(x, cache, start, terminal))
                    if terminal:
                        int(z.argmax())
                    sync()
                    if j:
                        trials.append(1000 * (perf_counter() - t))
                    if start and n == CHUNK:
                        t = perf_counter()
                        clone = restore(model, prior)
                        sync()
                        hits.append(1000 * (perf_counter() - t))
                        del clone
                costs[start, n, terminal] = median(trials)
    prior = (median(decode), median(v for (_, n, _), v in costs.items() if n == CHUNK),
             sorted(hits)[ceil(.95 * len(hits)) - 1], costs)
    _PRIORS[model] = prior
    return prior


class Engine:
    """FIFO admission, one decode sweep, then a bounded prefill decision."""

    def __init__(self, runtime, slots, priors):
        self.rt = runtime
        self.slots = slots
        self.decode_ms, self.chunk_ms, self.hit_ms, self.costs = priors
        self.active, self.queue = [], deque()
        self.memo = {}
        self.recent = deque(maxlen=32)
        self.pending = None
        self.history = []

    def choose(self):
        if self.pending:
            return self.pending[0]
        ready = [r for r in self.active if not r.sent]
        if not ready:
            return None
        return (next((r for r in ready if r.pos), None)
                or next((r for r in ready if r.skips >= 3), None)
                or min(ready, key=lambda r: (r.limit, -ceil(len(r.prompt) / CHUNK))))

    def forecast(self, r, debt=0.):
        now = perf_counter()
        d = median(self.recent) if self.recent else self.decode_ms
        live = [b for b in self.active if 0 < b.sent < b.limit]
        n = min(CHUNK, len(r.prompt) - r.pos)
        terminal = r.pos + n == len(r.prompt)
        if not terminal and tuple(r.prompt[:r.pos + n]) in self.memo:
            cost = self.hit_ms
        else:
            cost = self.costs.get((r.pos, n, terminal), 2 * self.chunk_ms)
        predicted = max((1000 * (now - b.last_at) + debt + cost + (j + 1) * d
                         for j, b in enumerate(live)), default=0.)
        return dict(request=r.id, past=r.pos, skips=r.skips, live=len(live),
                    chunk_ms=cost, decode_ms=d, debt_ms=debt, predicted_ms=predicted,
                    next_ms=(len(live) + int(terminal and r.limit > 1)) * d,
                    limit_ms=4.75 * d + .85 * self.chunk_ms)

    def prefill(self, r, allow_pause):
        end = min(r.pos + CHUNK, len(r.prompt))
        terminal = end == len(r.prompt)
        n = end - r.pos
        if self.pending:
            owner, op, key = self.pending
            assert owner is r
            z = next(op)
            self.pending = None
            via = 'resume'
        else:
            if not r.pos:
                for other in self.active:
                    if other is not r and not other.sent:
                        other.skips += 1
            key = tuple(r.prompt[:end]) if n == CHUNK and end < 768 else None
            if key is not None and not terminal and key in self.memo:
                r.cache = restore(self.rt.model, self.memo[key])
                return None, n, 'hit'
            ids = torch.tensor([r.prompt[r.pos:end]], device=self.rt.model.device)
            split = allow_pause and n == CHUNK
            op = self.rt.chunk(ids, r.cache, r.pos, terminal, split)
            z = next(op)
            if split:
                # No other prefill may overwrite this chain before resumption.
                self.pending = (r, op, key)
                return None, 0, 'pause'
            via = 'wide' if (r.pos, n) in WIDE else 'native'
        if key is not None and key not in self.memo:
            self.memo[key] = cache_copy(r.cache)
        return z, n, via

    def call(self, r, emit, row, pause=False):
        t = perf_counter()
        decoding = bool(r.sent)
        if decoding:
            via = 'expanded' if self.rt.decoder.expanded else 'pieces'
            z, n = self.rt.decoder.decode(r), 1
        else:
            z, n, via = self.prefill(r, pause)
        r.pos += n
        if z is not None:
            token = int(z.argmax(-1).item())
            emit(r.id, token)
            r.last_at = perf_counter()
            r.sent += 1
            r.last = token
        ms = 1000 * (perf_counter() - t)
        if decoding:
            self.recent.append(ms)
        row['calls'].append(dict(request=r.id, via=via, n=n, ms=ms, position=r.pos,
                                 emitted=r.sent if z is not None else None))
        return via, ms

    @torch.inference_mode(False)
    @torch.no_grad()
    def step(self, arrivals, emit):
        self.queue.extend(arrivals)
        row = dict(step=len(self.history), admitted=[], calls=[], action='decode',
                   forecast=None, second=None)
        while self.queue and len(self.active) < self.slots:
            req = self.queue.popleft()
            r = SimpleNamespace(id=req['request_id'], prompt=tuple(req['prompt_ids']),
                                limit=req['output_tokens'], sent=0, pos=0, skips=0,
                                cache=DynamicCache(config=self.rt.model.config))
            self.active.append(r)
            row['admitted'].append(r.id)
        row.update(active=len(self.active), queued=len(self.queue))
        for r in self.active:
            if r.sent:
                self.call(r, emit, row)
        r = self.choose()
        if r is not None:
            if self.pending:
                self.call(r, emit, row)
                row['action'] = 'resume'
            else:
                f = row['forecast'] = self.forecast(r)
                # Waiting priority affects selection only. ANY full chunk may yield.
                split = 4 <= f['live'] <= 7 and f['predicted_ms'] > f['limit_ms']
                via, elapsed = self.call(r, emit, row, split)
                row['action'] = 'pause' if via == 'pause' else 'one'
                b = self.choose()
                if b is not None and not self.pending:
                    debt = 0. if r.sent else max(0., f['chunk_ms'] - elapsed)
                    g = row['second'] = self.forecast(b, debt)
                    if g['live'] <= 3 and max(g['predicted_ms'], g['next_ms']) <= g['limit_ms']:
                        self.call(b, emit, row)
                        row['action'] = 'advance'
        self.active = [r for r in self.active if r.sent < r.limit]
        self.history.append(row)


@torch.inference_mode(False)
@torch.no_grad()
def make_engine(context, variant):
    """Build a fresh ANY engine around the judge's already loaded target."""
    if variant not in ('optimized', 'ablation'):
        raise ValueError(f'Unknown variant {variant!r}')
    runtime = Runtime(context.target, expanded=variant == 'optimized')
    return Engine(runtime, context.max_active, calibrate(runtime))

