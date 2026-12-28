"""Independent audit of public practice measurements. Standard library only."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

VARIANTS = ('baseline', 'optimized', 'ablation')


def load(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


def table(path, data):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def inspect(raw, trace, fixture, gold, variant):
    req = {r['request_id']: r for r in fixture}
    ids, times = raw['token_ids'], raw['commit_ms']
    assert set(times) == set(ids) == set(req) == set(gold)
    steady = [q for q, r in req.items() if r.get('steady')]
    trigger = min((times[q][3] for q in steady), default=None)
    assert trigger == trace['trigger_ms']
    release = {q: r['arrival_ms'] + (0 if q in steady else trigger or 0) for q, r in req.items()}
    assert release == raw['scheduled_arrival_ms']
    for q, r in req.items():
        assert len(ids[q]) == len(times[q]) == r['output_tokens']
        assert all(type(t) is int for t in ids[q])
        assert times[q] == sorted(times[q]) and times[q][0] >= release[q]
    pending, queue, active = list(req), [], []
    position, sent, via = Counter(), Counter(), Counter()
    suspended = None
    offset, calls = {}, []
    last_end = 0.
    for index, row in enumerate(trace['steps']):
        assert row['step'] == index
        assert last_end <= row['start_ms'] <= row['end_ms'] <= trace['finish_ms'] <= 90000
        last_end = row['end_ms']
        due = sorted((q for q in pending if release[q] <= row['start_ms']), key=release.get)
        assert row['arrivals'] == due
        for q in due:
            pending.remove(q)
            queue.append(q)
        take = queue[:8-len(active)]
        assert row['admitted'] == take
        active.extend(take)
        del queue[:len(take)]
        assert 1 <= len(active) == row['active'] <= 8 and row['queued'] == len(queue)
        decoders = [q for q in active if sent[q]]
        cs = row['calls']
        assert [c['request'] for c in cs[:len(decoders)]] == decoders
        pre = cs[len(decoders):]
        assert len(pre) == (0 if len(active)==len(decoders) else 1 + int(row['action']=='advance'))
        if variant == 'baseline' and pre:
            assert len(pre) == 1 and pre[0]['request'] == next(q for q in active if not sent[q])
        if suspended is not None:
            assert len(pre)==1 and pre[0]['request']==suspended and pre[0]['via']=='resume'
        stamp = row['start_ms']
        for j, c in enumerate(cs):
            q, op = c['request'], c['via']
            assert q in active
            via[op] += 1
            if j < len(decoders):
                expected = {'baseline':'stock','optimized':'expanded','ablation':'pieces'}[variant]
                assert op == expected and c['n'] == 1
            else:
                assert sent[q] == 0
                n = min(128, len(req[q]['prompt_ids']) - position[q])
                if op == 'pause':
                    assert n == 128 and c['n'] == 0 and suspended is None
                    f = row['forecast']
                    assert 4 <= f['live'] <= 7 and f['predicted_ms'] > f['limit_ms']
                    suspended = q
                else:
                    assert c['n'] == n
                    if op == 'resume':
                        assert suspended == q
                        suspended = None
            position[q] += c['n']
            assert c['position'] == position[q]
            if position[q] >= len(req[q]['prompt_ids']):
                at = times[q][sent[q]]
                assert stamp <= at <= row['end_ms']
                stamp = at
                sent[q] += 1
                offset[q, sent[q]] = len(calls)
                assert sent[q] == c['emitted']
            else:
                assert c['emitted'] is None
            calls.append(c)
        active = [q for q in active if sent[q] < req[q]['output_tokens']]
    assert not (active or pending or queue or suspended)
    assert all(sent[q] == len(ids[q]) for q in req)
    ttfts = sorted((v[0] - release[q], q) for q, v in times.items())
    ttft, tail = ttfts[math.ceil(.95 * len(ttfts)) - 1]
    gap, owner, output = max(((b - a, q, i + 2) for q in steady
        for i, (a, b) in enumerate(zip(times[q], times[q][1:]))), default=(0., '', 0))
    window = calls[offset[owner, output-1]+1:offset[owner, output]+1] if steady else []
    return dict(exact_fraction=sum(ids[q] == gold[q] for q in req) / len(req),
        ttft_ms=ttft, worst_gap_ms=gap, makespan_ms=max(v[-1] for v in times.values())-min(release.values()),
        peak_allocated_mib=raw['peak_allocated_mib'], primary_ms=gap if steady else ttft,
        hits=via['hit'], pauses=via['pause'], native=via['native'],
        advances=sum(r['action']=='advance' for r in trace['steps']),
        decodes_through_p95=sum(c['emitted'] is not None and c['emitted']>1 for c in calls[:offset[tail,1]+1]),
        ttft_request=tail, gap_request=owner, gap_output=output,
        gap_operations=' '.join(c['via'] for c in window))


def audit(path):
    folder = path.parent / (path.stem + '_evidence')
    raw, fixture, gold = load(path), load(folder/'inputs.json'), load(folder/'oracle.json')
    assert set(raw['workloads']) == set(fixture) == set(gold)
    records, summary = [], []
    for name, arms in raw['workloads'].items():
        assert set(arms) == set(VARIANTS)
        pressure = any(r['steady'] for r in fixture[name])
        for p in VARIANTS:
            trials = arms[p]['trials']
            assert len(trials) == 3
            items = []
            for t, trial in enumerate(trials, 1):
                trace = load(folder/f'{name}-{p}-{t}.json')
                values = inspect(trial, trace, fixture[name], gold[name], p)
                records.append(dict(workload=name, variant=p, trial=t, **values))
                items.append(values)
            stats = {key:median(x[key] for x in items) for key in items[0]
                     if key not in ('ttft_request','gap_request','gap_output','gap_operations')}
            stats['exact_fraction'] = min(x['exact_fraction'] for x in items)
            if p == 'baseline':
                assert stats['exact_fraction'] == 1, 'Reference drift'
                base = stats
            guard = (stats['makespan_ms'] <= 1.25 * base['makespan_ms'] and
                     (not pressure or stats['ttft_ms'] <= 1.25 * base['ttft_ms']))
            valid = guard and stats['exact_fraction']==1
            ratio = base['primary_ms']/max(.001, stats['primary_ms'])
            summary.append(dict(workload=name, variant=p, eligible=valid, guards=guard,
                                stock_x=ratio, margin_ms=base['primary_ms']/2-stats['primary_ms'], **stats))
            print(f"{name:12} {p:10} {ratio:.3f}x   eligible={valid}   primary={stats['primary_ms']:.2f} ms")
    table(folder/'trials.csv', records)
    table(folder/'summary.csv', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path, nargs='?', default=Path('results/practice.json'))
    audit(parser.parse_args().path)

