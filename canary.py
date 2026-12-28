"""Check the official public canary in a separate process before timing."""
from types import SimpleNamespace

import torch
import transformers

from audit import VARIANTS, inspect, load
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from practice import ROOT
from replay import reference, replay


def check(ctx, oracle):
    request = dict(oracle["request"], steady=False)
    key = request["request_id"]
    expected = oracle["expected_token_ids"]
    if reference(ctx.target, request) != expected:
        raise ValueError("The singleton reference differs from the public oracle")
    for variant in VARIANTS:
        sample, trace = replay(ctx, variant, [request])
        observed = sample["token_ids"][key]
        if observed != expected:
            raise ValueError(f"{variant} produced {observed}, expected {expected}")
        inspect(sample, trace, [request], {key: expected}, variant)
        print(variant, observed)


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for replay checks")
    oracle = load(ROOT / "public-oracle.json")
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_name() == oracle["gpu"]
    assert torch.__version__ == oracle["torch"]
    assert transformers.__version__ == oracle["transformers"]
    assert (TARGET, TARGET_REVISION) == (oracle["target"], oracle["revision"])
    torch.set_grad_enabled(False)
    model = transformers.Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    ).eval().to("cuda")
    ctx = SimpleNamespace(target=model, device="cuda", max_active=8, eos_id=model.config.eos_token_id)
    check(ctx, oracle)


if __name__ == "__main__":
    main()
