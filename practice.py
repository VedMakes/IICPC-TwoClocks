"""Execute the frozen adapter and write fresh public practice records on Colab T4."""
import argparse
import gc
import hashlib
import random
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoTokenizer, DynamicCache, Qwen2ForCausalLM

from audit import VARIANTS, audit, inspect, load, save
from benchmark.prepare_inputs import prepare, TARGET, TARGET_REVISION
from replay import WARM, factory, reference, replay
from submission import Expanded, WIDE, prepare_kv

ROOT = Path(__file__).resolve().parent


def same(a, b):
    return a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8),
                                               b.contiguous().view(torch.uint8))


def check_cache(candidate, gold, factor):
    if isinstance(candidate, Expanded):
        assert candidate.length == gold.get_seq_length()
        for dest, layer in zip(candidate.dest, gold.layers):
            actual = dest[:, :, :, :candidate.length]
            expected = prepare_kv(layer.keys, layer.values, factor).expand_as(actual)
            assert same(actual, expected)
            assert same((actual[0, :, 0] / factor).half(), layer.keys[0])
            assert same(actual[1, :, 0].half(), layer.values[0])
    else:
        assert len(candidate.layers) == len(gold.layers)
        for a, b in zip(candidate.layers, gold.layers):
            assert same(a.keys, b.keys) and same(a.values, b.values)


@torch.no_grad()
def strict_probe(engine, prompt, count, expected=None, split=False):
    """Independent stock history, graph overwrite, full cache and continuation."""
    rt = engine.rt
    model = rt.model
    x = torch.tensor([prompt], device=model.device)
    cache = DynamicCache(config=model.config)
    gold = DynamicCache(config=model.config)
    for j, part in enumerate(x.split(128, dim=1)):
        start = j * 128
        terminal = start + part.shape[1] == len(prompt)
        ref = model(input_ids=part, past_key_values=gold, use_cache=True).logits[:, -1, :]
        pause = split and part.shape[1] == 128
        op = rt.chunk(part, cache, start, terminal, pause)
        if pause:
            middle = next(op)
            assert middle is None
        z = next(op)
        if terminal:
            z = z.clone()
        else:
            assert z is None
        check_cache(cache, gold, rt.decoder.factor)
    # Overwrite borrowed graph buffers with unrelated input before the cache check.
    for width in {128, part.shape[1]}:
        junk = torch.full((1, width), 21, device=model.device)
        next(rt.chunk(junk, DynamicCache(config=model.config), 0, True))
    check_cache(cache, gold, rt.decoder.factor)
    r = SimpleNamespace(cache=cache, pos=len(prompt), sent=0)
    seq = []
    for i in range(count):
        if i:
            token = torch.tensor([[r.last]], device=model.device)
            ref = model(input_ids=token, past_key_values=gold, use_cache=True).logits[:, -1, :]
            z = rt.decoder.decode(r)
            r.pos += 1
            check_cache(r.cache, gold, rt.decoder.factor)
        assert same(z, ref) and bool(torch.isfinite(z).all()), (len(prompt), i + 1, 'logit drift')
        r.last = int(z.argmax())
        r.sent += 1
        seq.append(r.last)
    if expected is not None:
        assert seq == expected, 'Archived C1 disagreement'
    return seq


def qualify(context):
    data = load(ROOT/'tests/regressions.json')
    rows = []
    for variant in ('optimized', 'ablation'):
        eng = factory(context, variant)
        for name in ('c1','original'):
            for i,prompt in enumerate(data[name][:4]):
                expected = data['c1_saved'][i] if name == 'c1' else None
                seq = strict_probe(eng, prompt, 32, expected, split=True)
                rows.append(dict(variant=variant, case=name, index=i, ids=seq))
                save(ROOT/'results/qualification.json', rows)
        for offset, width in sorted(WIDE | {(0,17), (128,63), (640,126)}):
            rng = random.Random(8500 + offset + width)
            p = [rng.randrange(17,100000) for _ in range(offset + width)]
            seq = strict_probe(eng, p, 64 if len(p)==768 else 3, split=True)
            rows.append(dict(variant=variant, case='shape', offset=offset, width=width, ids=seq))
            save(ROOT/'results/qualification.json', rows)
        print('Strict logits and KV passed',variant,flush=True)
        del eng


def mini(public):
    burst = [dict(x, arrival_ms=0, output_tokens=6, prompt_ids=x['prompt_ids'][:128])
             for x in public['burst'][:4]]
    pressure = [dict(x, output_tokens=12 if x['steady'] else 4)
                for x in public['pressure'][:6]]
    return dict(burst=burst, pressure=pressure)


def measure(context, env, suite, inputs):
    path = ROOT/'results'/f'{suite}.json'
    folder = path.parent/(suite+'_evidence')
    save(folder/'inputs.json', inputs)
    oracle = {k:{r['request_id']:reference(context.target, r) for r in data}
              for k,data in inputs.items()}
    save(folder/'oracle.json', oracle)
    variants = ('optimized',) if suite=='mini' else VARIANTS
    raw = dict(environment=env, workloads={k:{p:dict(trials=[]) for p in variants} for k in inputs})
    orders = []
    for rep in range(1 if suite=='mini' else 3):
        for index,name in enumerate(inputs):
            offset = (rep + index) % len(variants)
            for p in variants[offset:]+variants[:offset]:
                orders.append(dict(workload=name,variant=p,trial=rep+1))
    save(folder/'order.json', orders)
    for item in orders:
        k,p,t = item['workload'],item['variant'],item['trial']
        print(suite,k,p,t,flush=True)
        gc.collect()
        replay(context,p,WARM)
        sample,trace = replay(context,p,inputs[k])
        save(folder/f'{k}-{p}-{t}.json', trace)
        raw['workloads'][k][p]['trials'].append(sample)
        save(folder/'progress.json', raw)
        detail = inspect(sample,trace,inputs[k],oracle[k],p)
        if detail['exact_fraction'] != 1:
            errors = [dict(request=q, output=i+1, expected=a, got=b)
                      for q,ids in sample['token_ids'].items()
                      for i,(a,b) in enumerate(zip(oracle[k][q],ids)) if a!=b]
            save(folder/'failure.json', dict(**item,errors=errors))
            raise RuntimeError(f'Token mismatch in {item}, first error {errors[0]}')
    save(path, raw)
    if suite != 'mini':
        audit(path)
    else:
        print('Both public-derived mini traces matched the singleton oracle.')
    (folder/'progress.json').unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stress', action='store_true', help='Also repeat seven C12 stress traces')
    parser.add_argument('--mini', action='store_true', help='Run only the optimized public-derived mini pair')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Keep Python assertions enabled for the audit')
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name().split()[-1]=='T4'
    assert torch.__version__=='2.12.0+cu126' and transformers.__version__=='5.15.1'
    torch.set_grad_enabled(False)
    canary = load(ROOT/'adapter-canary.json')
    assert torch.tensor(canary['next_token_logits']).argmax(-1).tolist()==canary['expected_token_ids']
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    public = prepare(load(ROOT/'public-workloads.json'),tokenizer)
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16,
                                            attn_implementation='sdpa').eval().to('cuda')
    ctx = SimpleNamespace(target=model, device='cuda', max_active=8, eos_id=tokenizer.eos_token_id)
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               transformers=transformers.__version__, target_revision=TARGET_REVISION,
               cuda=torch.version.cuda, target=TARGET, clock='host callback perf_counter',
               adapter_sha256=hashlib.sha256((ROOT/'submission.py').read_bytes()).hexdigest())
    print(env,flush=True)
    if args.mini:
        measure(ctx,env,'mini',mini(public))
        return
    qualify(ctx)
    measure(ctx,env,'practice',public)
    if args.stress:
        measure(ctx,env,'stress',load(ROOT/'tests/stress.json'))


if __name__=='__main__':
    try:
        main()
    except Exception:
        save(ROOT/'results/failure.json',dict(args=sys.argv[1:],error=traceback.format_exc()))
        raise

