import sys
import time
import gc
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))

import torch
import torch.nn.functional as F

from submission.model import NextGen
from train import training_loss, MetricDiscriminator, comp_mag

torch.manual_seed(0)

a = SimpleNamespace(
    spec_loss_weight=1.0,
    clean_loss_weight=0.2,
    sisdr_weight=0.1,
    mrstft_weight=0.3,
    phase_weight=0.0,
    envelope_weight=0.0
)

configs = [
    (96, 6),
    (96, 12),
    (96, 18),
    (128, 8),
    (160, 8),
    (192, 7)
]

print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("BF16 supported:", torch.cuda.is_bf16_supported(), flush=True)

def benchmark(channels, blocks, batch, clean_weight):
    a.clean_loss_weight = clean_weight

    model = NextGen(
        channels=channels,
        blocks=blocks
    ).cuda().train()

    disc = MetricDiscriminator().cuda().train()

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    dopt = torch.optim.Adam(disc.parameters(), lr=1e-4)

    y = torch.randn(batch, 64000, device="cuda") * 0.05
    x = y + torch.randn_like(y) * 0.03

    params = sum(p.numel() for p in model.parameters())

    torch.cuda.reset_peak_memory_stats()
    times = []

    for step in range(4):
        torch.cuda.synchronize()
        t0 = time.time()

        opt.zero_grad(set_to_none=True)

        loss, wave = training_loss(
            model, x, y, a, return_wave=True
        )

        cln = comp_mag(model, y[:, :32000])
        enh = comp_mag(model, wave[:, :32000])

        metric = F.mse_loss(
            disc(cln, enh),
            torch.ones(batch, device="cuda")
        )

        loss = loss + 0.25 * metric

        assert torch.isfinite(loss)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            10.0,
            error_if_nonfinite=True
        )

        opt.step()

        dopt.zero_grad(set_to_none=True)

        dloss = (
            F.mse_loss(
                disc(cln.detach(), cln.detach()),
                torch.ones(batch, device="cuda")
            )
            + F.mse_loss(
                disc(cln.detach(), enh.detach()),
                torch.full((batch,), 0.6, device="cuda")
            )
        )

        dloss.backward()
        dopt.step()

        torch.cuda.synchronize()

        if step > 0:
            times.append(time.time() - t0)

        mem = torch.cuda.max_memory_allocated() / 2**30

        if mem > 32:
            print(
                f"OVER LIMIT: {mem:.2f} GiB",
                flush=True
            )
            break

    avg = sum(times) / max(1, len(times))

    print(
        f"channels={channels} blocks={blocks} "
        f"batch={batch} clean={clean_weight} "
        f"params={params:,} mem={mem:.2f}GiB "
        f"step={avg:.3f}s "
        f"{'PASS' if mem <= 32 else 'FAIL'}",
        flush=True
    )

for channels, blocks in configs:
    for clean_weight in [0.2, 0.0]:
        for batch in [2, 4]:
            gc.collect()
            torch.cuda.empty_cache()

            print(
                f"\nTesting {channels}x{blocks}, "
                f"batch={batch}, clean={clean_weight}",
                flush=True
            )

            try:
                benchmark(
                    channels, blocks,
                    batch, clean_weight
                )
            except Exception as e:
                print(
                    f"FAILED: {type(e).__name__}: {e}",
                    flush=True
                )

            gc.collect()
            torch.cuda.empty_cache()

print("\nBENCHMARK COMPLETE", flush=True)
