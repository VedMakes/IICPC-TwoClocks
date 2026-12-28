"""Tiny CPU model exercises interfaces and arithmetic. No T4 timing claims."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import practice
from audit import audit, inspect, load, save
from replay import fixture, reference, replay
from submission import make_engine, WIDE


def inputs():
    burst = [fixture(i, [21] * 128 + [30+i] * (n-128), 1 + i % 4)
             for i,n in enumerate([257,256,256,129,160,191,192,255,384,768,256,129])]
    burst[10]['prompt_ids'] = burst[1]['prompt_ids'].copy()
    pressure = [fixture(i,[i+31]*n,12 if i<4 else 3)
                for i,n in enumerate([1,32,128,64,768,381,127,128,257])]
    for r in pressure[:4]:
        r['steady'] = True
    pressure[-1]['arrival_ms'] = 5
    return dict(burst=burst,pressure=pressure)


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(615)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=512,hidden_size=96,num_hidden_layers=2,num_attention_heads=12,
            num_key_value_heads=2,head_dim=8,intermediate_size=128,
            attn_implementation='sdpa')).eval().half()
        cls.ctx = SimpleNamespace(target=model,device='cpu',eos_id=0,max_active=8)

    def test_shapes_and_max_history(self):
        for p in ('optimized','ablation'):
            engine = make_engine(self.ctx,p)
            for start,n in sorted(WIDE | {(0,17),(128,63),(640,126)}):
                ids = [(i*13+7)%502 for i in range(start+n)]
                practice.strict_probe(engine,ids,64 if len(ids)==768 else 3,split=True)

    def test_protected_pause_and_independent_owners(self):
        # A protected 256-token request must yield twice, including its later chunk.
        group = [fixture(i,[30+i]*32,10) for i in range(4)]+[fixture(4,[42]*256,3)]
        for variant in ('optimized','ablation'):
            e = make_engine(self.ctx,variant)
            other = make_engine(self.ctx,variant)
            expected = {r['request_id']:reference(self.ctx.target,r) for r in group}
            got = {q:[] for q in expected}
            def emit(q,v):
                got[q].append(v)
            while not all(got[str(i)] for i in range(4)):
                e.step(group[:4] if not e.history else [],emit)
            # Reconstruct a waiting request at the skip threshold.
            old = e.choose
            def choose():
                r = old()
                if r is not None:
                    r.skips = 3
                return r
            e.choose = choose
            e.forecast = lambda r,debt=0:dict(live=4,predicted_ms=100,limit_ms=90,
                                               chunk_ms=20,next_ms=80,skips=r.skips)
            e.step(group[4:],emit)
            self.assertIsNotNone(e.pending)
            self.assertFalse(other.memo or other.history or other.active or other.pending)
            other.step([fixture('other',[77]*128,1)],lambda *_:None)
            while e.active:
                e.step([],emit)
            self.assertEqual(expected,got)
            self.assertEqual([x['action'] for x in e.history].count('pause'),2)
            self.assertEqual([x['action'] for x in e.history].count('resume'),2)

    def test_all_trials_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(practice,'ROOT',Path(tmp)):
            practice.measure(self.ctx,dict(gpu='CPU regression'),'test',inputs())
            path = Path(tmp)/'results/test.json'
            sample = load(path)
            self.assertEqual(len(audit(path)),6)
            variants = sample['workloads']['burst']
            self.assertEqual(variants['optimized']['trials'][0]['token_ids'],
                             variants['baseline']['trials'][1]['token_ids'])
            trace = load(path.parent/'test_evidence/burst-optimized-1.json')
            self.assertTrue(any(c['via']=='hit' for s in trace['steps'] for c in s['calls']))
            self.assertTrue(any(s['queued'] for s in trace['steps']))
            variants['optimized']['trials'][0]['token_ids']['0'][0] += 1
            save(path,sample)
            row = next(x for x in audit(path) if x['workload']=='burst' and x['variant']=='optimized')
            self.assertFalse(row['eligible'])

    def test_pressure_clock_and_bad_release(self):
        f = inputs()['pressure']
        raw, trace = replay(self.ctx,'optimized',f)
        expected = {r['request_id']:reference(self.ctx.target,r) for r in f}
        values = inspect(raw,trace,f,expected,'optimized')
        self.assertEqual(values['exact_fraction'],1.)
        at = min(raw['commit_ms'][str(i)][3] for i in range(4))
        self.assertEqual(raw['scheduled_arrival_ms']['8'],at+5)
        raw['scheduled_arrival_ms']['8'] -= 1
        with self.assertRaises(AssertionError):
            inspect(raw,trace,f,expected,'optimized')

    def test_eos_and_empty_step(self):
        p = fixture('eos',[33]*128,4)
        expected = reference(self.ctx.target,p)
        context = SimpleNamespace(**vars(self.ctx))
        context.eos_id = expected[0]
        engine = make_engine(context,'optimized')
        got = []
        def emit(q,t):
            got.append(t)
        self.assertIsNone(engine.step([],emit))
        engine.step([p],emit)
        while engine.active:
            engine.step([],emit)
        self.assertEqual(expected,got)
        with self.assertRaises(ValueError):
            make_engine(context,'unknown')


if __name__=='__main__':
    unittest.main()

