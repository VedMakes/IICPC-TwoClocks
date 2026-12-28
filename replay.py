"""Local driver. Only this file sees future requests and steady-stream labels."""
import math
import time
from collections import Counter, deque
from types import SimpleNamespace

import torch
from transformers import DynamicCache

from submission import make_engine


def fixture(q, prompt, count):
    return dict(request_id=str(q), prompt_ids=prompt, arrival_ms=0,
                output_tokens=count, steady=False)


WARM = [fixture('a', [17] * 32, 3), fixture('b', [21] * 160, 3)]


@torch.no_grad()
def reference(model, req):
    cache = DynamicCache(config=model.config)
    x = torch.tensor([req['prompt_ids']], device=model.device)
    for part in x.split(128, dim=1):
        z = model(input_ids=part, past_key_values=cache, use_cache=True).logits[:, -1, :]
    tokens = []
    for j in range(req['output_tokens']):
        if j:
            z = model(input_ids=tokens[-1], past_key_values=cache, use_cache=True).logits[:, -1, :]
        tokens.append(z.argmax(-1, keepdim=True))
    return torch.cat(tokens, dim=1)[0].tolist()


class Baseline:
    def __init__(self, context):
        self.net, self.slots = context.target, context.max_active
        self.active, self.queue, self.history = [], deque(), []

    @torch.no_grad()
    def step(self, arrivals, emit):
        row = dict(step=len(self.history), admitted=[], calls=[], action='decode')
        self.queue.extend(arrivals)
        while self.queue and len(self.active) < self.slots:
            r = self.queue.popleft()
            self.active.append(SimpleNamespace(id=r['request_id'], prompt=r['prompt_ids'],
                limit=r['output_tokens'], pos=0, sent=0, cache=DynamicCache(config=self.net.config)))
            row['admitted'].append(r['request_id'])
        row.update(active=len(self.active), queued=len(self.queue))
        sweep = [r for r in self.active if r.sent]
        first = next((r for r in self.active if not r.sent), None)
        if first is not None:
            row['action'] = 'one'
            sweep.append(first)
        for r in sweep:
            t = time.perf_counter()
            ids = [r.last] if r.sent else r.prompt[r.pos:r.pos + 128]
            x = torch.tensor([ids], device=self.net.device)
            z = self.net(input_ids=x, past_key_values=r.cache, use_cache=True).logits[:, -1, :]
            r.pos += len(ids)
            if r.pos >= len(r.prompt):
                r.last = int(z.argmax(-1).item())
                emit(r.id, r.last)
                r.sent += 1
            row['calls'].append(dict(request=r.id, n=len(ids), via='stock', position=r.pos,
                                     emitted=r.sent or None, ms=1000 * (time.perf_counter() - t)))
        self.active = [r for r in self.active if r.sent < r.limit]
        self.history.append(row)


def factory(context, variant):
    return Baseline(context) if variant == 'baseline' else make_engine(context, variant)


def replay(context, variant, fixture_rows):
    engine = factory(context, variant)
    req = {r['request_id']: r for r in fixture_rows}
    assert len(req) == len(fixture_rows)
    steady = {q for q, r in req.items() if r.get('steady', False)}
    assert len(steady) in (0, 4)
    release = {q: r['arrival_ms'] for q, r in req.items() if not steady or q in steady}
    pending, seen = list(req), set()
    tokens = {q: [] for q in req}
    stamps = {q: [] for q in req}
    remaining = sum(r['output_tokens'] for r in req.values())
    target = context.target
    cuda = target.device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trigger = None

    def elapsed():
        return 1000 * (time.perf_counter() - start)

    def emit(q, token):
        nonlocal remaining, trigger
        now = elapsed()
        assert type(q) is str and q in seen and now >= release[q]
        assert type(token) is int and 0 <= token < target.config.vocab_size
        count[q] += 1
        assert count[q] <= 8 and len(tokens[q]) < req[q]['output_tokens']
        tokens[q].append(token)
        stamps[q].append(now)
        remaining -= 1
        if trigger is None and q in steady and len(tokens[q]) == 4:
            trigger = now
            for key, r in req.items():
                if key not in steady:
                    release[key] = trigger + r['arrival_ms']

    while remaining:
        now = elapsed()
        if now > 90000:
            raise TimeoutError('Replay exceeded the 90 second deadline')
        due = sorted((q for q in pending if release.get(q, math.inf) <= now), key=release.get)
        if not due and all(len(tokens[q]) == req[q]['output_tokens'] for q in seen):
            next_time = min((release[q] for q in pending if q in release), default=math.inf)
            if not math.isfinite(next_time):
                raise ValueError('No releasable requests')
            time.sleep(max(0., next_time - now) / 1000)
            continue
        batch = []
        for q in due:
            pending.remove(q)
            seen.add(q)
            r = req[q]
            batch.append(dict(request_id=q, arrival_ms=release[q],
                              prompt_ids=list(r['prompt_ids']), output_tokens=r['output_tokens']))
        count = Counter()
        result = engine.step(batch, emit)
        if result is not None:
            raise TypeError('step must return None')
        row = engine.history[-1]
        row.update(start_ms=now, end_ms=elapsed(), arrivals=due)
        if not row['calls']:
            raise RuntimeError('No progress')
    if cuda:
        torch.cuda.synchronize()
    finish = elapsed()
    if finish > 90000:
        raise TimeoutError('Replay exceeded the 90 second deadline')
    assert not engine.active and not engine.queue and not pending
    raw = dict(peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.,
               token_ids=tokens, scheduled_arrival_ms=release, commit_ms=stamps)
    trace = dict(trigger_ms=trigger, finish_ms=finish, steps=engine.history)
    if variant != 'baseline':
        trace['calibration_ms'] = dict(decode=engine.decode_ms, chunk=engine.chunk_ms, hit=engine.hit_ms)
    return raw, trace

