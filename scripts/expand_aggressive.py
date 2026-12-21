import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "cli")
)

import torch
from submission.model import NextGen
from safetensors.torch import load_file, save_file

torch.manual_seed(0)
torch.set_num_threads(4)

sd = load_file("pretrained/nextgen72.safetensors")

original = NextGen(
    residual_filter=True,
    filter_mode="time3"
).eval()

original.load_state_dict(sd, strict=True)

configs = [
    ("advanced", "tf9", 18, False),
    ("ultra", "tf25", 30, True),
    ("max", "tf25", 48, True)
]

for name, mode, blocks, skip in configs:

    model = NextGen(
        residual_filter=True,
        filter_mode=mode,
        blocks=blocks,
        encoder_skip=skip
    )

    dst = model.state_dict()

    with torch.no_grad():

        for key, value in sd.items():

            if key.startswith("residual_head."):
                continue

            assert key in dst
            assert dst[key].shape == value.shape

            dst[key].copy_(value)

        old_k = original.n_taps
        new_k = model.n_taps

        for suffix in ("weight", "bias"):

            key = "residual_head." + suffix

            dst[key].zero_()

            for i, offset in enumerate(original.offsets):

                j = model.offsets.index(offset)

                dst[key][j].copy_(sd[key][i])

                dst[key][new_k+j].copy_(
                    sd[key][old_k+i]
                )

        if blocks > 6:

            for i in range(6, blocks):

                for axis in ("time", "freq"):

                    prefix = f"backbone.{i}.{axis}."

                    for suffix in [
                        "attn.out_proj.weight",
                        "attn.out_proj.bias",
                        "conv.weight",
                        "conv.bias",
                        "ff.2.weight",
                        "ff.2.bias"
                    ]:
                        dst[prefix + suffix].zero_()

    model.load_state_dict(dst, strict=True)
    model.eval()

    max_error = 0.0

    for length in [16000, 32000, 33127]:

        x = torch.randn(1, length) * 0.05

        with torch.no_grad():

            y_old = original(x)
            y_new = model(x)

        assert y_new.shape == x.shape
        assert torch.isfinite(y_new).all()

        error = (y_old - y_new).abs().max().item()

        max_error = max(max_error, error)

        assert torch.allclose(
            y_old, y_new,
            atol=1e-5,
            rtol=1e-5
        ), f"{name}: identity test failed"

    n = sum(p.numel() for p in model.parameters())

    assert n <= 15000000

    path = f"pretrained/nextgen72_{name}.safetensors"

    save_file(
        {
            k: v.detach().cpu().contiguous()
            for k, v in model.state_dict().items()
        },
        path
    )

    print("=" * 50)
    print("Model:", name)
    print("Parameters:", f"{n:,}")
    print("Offsets:", model.offsets)
    print("Blocks:", blocks)
    print("Encoder skip:", skip)
    print("Maximum waveform difference:", max_error)
    print("Saved:", path)
    print("Identity test PASSED")

print("ALL V6 EXPANSIONS PASSED")
