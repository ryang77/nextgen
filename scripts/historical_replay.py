from pathlib import Path
import hashlib

import torch
from safetensors.torch import load_file


def build_replay(
    dataset, build_model, teacher_paths,
    output, device, pesq_fn, comp_mag,
    count=1024, seed=2026
):
    teachers = []

    for path in teacher_paths:
        m = build_model(16000).to(device).eval()
        m.load_state_dict(
            load_file(str(path)),
            strict=True
        )
        teachers.append(m)

    rng = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(dataset), generator=rng
    )[:count].tolist()

    clean_cache = []
    enhanced_cache = []
    score_cache = []
    teacher_cache = []
    crop_cache = []

    skipped = 0

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)

        with torch.inference_mode():
            for i, idx in enumerate(indices):
                x, y = dataset[idx]

                x = x.unsqueeze(0).to(device)
                y = y.unsqueeze(0).to(device)

                ref = y[:, :32000]
                ref_np = ref[0].cpu().numpy()

                cln = comp_mag(
                    teachers[0], ref
                )[0].cpu()

                records = []

                for teacher_id, teacher in enumerate(teachers):
                    est = teacher(x)[:, :32000]

                    assert torch.isfinite(est).all()

                    try:
                        raw = float(
                            pesq_fn(
                                16000,
                                ref_np,
                                est[0].cpu().numpy(),
                                "wb"
                            )
                        )
                    except Exception:
                        records = []
                        break

                    if not torch.isfinite(
                        torch.tensor(raw)
                    ):
                        records = []
                        break

                    target = min(
                        max((raw - 1) / 3.5, 0.0),
                        1.0
                    )

                    enh = comp_mag(
                        teacher, est
                    )[0].cpu()

                    records.append(
                        (enh, target, teacher_id)
                    )

                if len(records) == len(teachers):
                    for enh, target, tid in records:
                        clean_cache.append(cln)
                        enhanced_cache.append(enh)
                        score_cache.append(target)
                        teacher_cache.append(tid)
                        crop_cache.append(idx)
                else:
                    skipped += 1

                if (i + 1) % 64 == 0:
                    print(
                        f"Replay crops {i+1}/{len(indices)} "
                        f"valid pairs={len(score_cache)} "
                        f"skipped={skipped}",
                        flush=True
                    )

    assert len(score_cache) > 0

    payload = {
        "clean": torch.stack(clean_cache).float(),
        "est": torch.stack(enhanced_cache).float(),
        "target": torch.tensor(score_cache),
        "teacher": torch.tensor(teacher_cache),
        "crop_index": torch.tensor(crop_cache),
        "seed": seed,
        "teacher_sha256": [
            hashlib.sha256(
                Path(path).read_bytes()
            ).hexdigest()
            for path in teacher_paths
        ]
    }

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    tmp = output.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(output)

    print("Replay dataset saved:", output)
    print("Valid examples:", len(score_cache))
    print("Skipped crops:", skipped)
    print("Clean shape:", payload["clean"].shape)
    print("Estimate shape:", payload["est"].shape)

    for tid in range(len(teachers)):
        mask = payload["teacher"] == tid
        print(
            f"Teacher {tid} mean PESQ:",
            float(payload["target"][mask].mean() * 3.5 + 1)
        )
