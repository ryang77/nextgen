"""Train the FullSubNet baseline on the 28-speaker paired set.

project_b/scripts/ (it imports cli/submission/model.py).

Everything that must stay IDENTICAL between baseline and modified runs is a CLI flag
or fixed constant here: split seed, crop, optimizer, lr, batch size, epochs, selection rule.

Modification flags (all default to baseline behavior except --select/--cosine, which you
should set identically on the control run):
  --spec-loss-weight  compressed spectral loss on the reconstructed output
  --remix-prob        remix clean_i + noise_j (noise = noisy - clean) at random SNR
  --select            'loss' (dev mask MSE) or 'score' (dev PESQ/STOI/SI-SDR composite)
  --cosine            cosine LR decay
  --clean-loss-weight Austin's clean-input identity loss
"""
import argparse, hashlib, json, math, random, shutil, sys, time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import multiprocessing as mp
import random
from historical_replay import build_replay
from concurrent.futures import ProcessPoolExecutor
from safetensors.torch import load_file
from pesq import pesq as pesq_fn
from pystoi import stoi as stoi_fn
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset

SR = 16_000


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--cli-dir", default=str(Path(__file__).resolve().parents[1] / "cli"))
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)   # must be > num_groups_in_drop_band (2)
    p.add_argument("--lr", type=float, default=1e-3)       # paper: Adam, 1e-3
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--crop-sec", type=float, default=4.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)          # training seed
    p.add_argument("--limit-files", type=int, default=0)   # >0: only first N train files (overfit test)
    p.add_argument("--dev-full-n", type=int, default=40)   # full utterances for PESQ/STOI/SI-SDR/peak logging
    p.add_argument("--resume", action="store_true")
    p.add_argument("--train-manifest", required=True, type=Path)
    p.add_argument("--dev-manifest", required=True, type=Path)
    p.add_argument("--clean-loss-weight", type=float, default=0.0,
                   help="Optional clean-input identity mask loss; 0 is the baseline.")
    p.add_argument("--spec-loss-weight", type=float, default=0.0,
                   help="Compressed spectral loss on reconstructed output; 0 disables.")
    p.add_argument("--remix-prob", type=float, default=0.0,
                   help="Probability a training sample is remixed (clean_i + noise_j).")
    p.add_argument("--remix-snr", type=float, nargs=2, default=(0.0, 20.0))
    p.add_argument("--select", choices=("loss", "score"), default="loss")
    p.add_argument("--cosine", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    # ---- metric discriminator (MetricGAN-style PESQ surrogate). 0 = off = old behaviour.
    p.add_argument("--init-from", default=None,
                   help="Start from these weights (best.safetensors of an earlier run).")
    p.add_argument("--metric-weight", type=float, default=0.0,
                   help="Weight of the generator's metric loss (D(clean, est) -> 1). 0 disables D.")
    p.add_argument("--metric-sec", type=float, default=2.0,
                   help="Seconds of each crop used for the metric path (saves memory and PESQ time).")
    p.add_argument("--d-lr", type=float, default=5e-4)
    p.add_argument("--d-warmup", type=int, default=300,
                   help="Steps that train D only, before its gradient reaches the enhancer.")
    p.add_argument("--pesq-workers", type=int, default=4)
    p.add_argument("--sisdr-weight", type=float, default=0.0)
    p.add_argument("--mrstft-weight", type=float, default=0.0)
    p.add_argument("--init-disc-from", default=None)
    p.add_argument("--phase-weight", type=float, default=0.0)
    p.add_argument("--envelope-weight", type=float, default=0.0)
    p.add_argument("--replay-cache", default=None)
    p.add_argument("--build-replay-cache", default=None)
    p.add_argument("--replay-v1", default=None)
    p.add_argument("--replay-count", type=int, default=1024)
    return p.parse_args()


# ---------------------------------------------------------------- metric discriminator
class MetricDiscriminator(nn.Module):
    """Predicts normalized PESQ, (PESQ-1)/3.5, from (clean, estimate) compressed magnitudes.
    CMGAN/MP-SENet style. Training-only: never saved into the submission checkpoint."""

    def __init__(self, ch=16):
        super().__init__()
        sn = nn.utils.spectral_norm
        layers, cin = [], 2
        for cout in (ch, 2 * ch, 4 * ch, 8 * ch):
            layers += [sn(nn.Conv2d(cin, cout, 4, 2, 1, bias=False)),
                       nn.InstanceNorm2d(cout, affine=True), nn.PReLU(cout)]
            cin = cout
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(),
                                  sn(nn.Linear(8 * ch, 4 * ch)), nn.Dropout(0.3),
                                  nn.PReLU(4 * ch), sn(nn.Linear(4 * ch, 1)), nn.Sigmoid())

    def forward(self, clean_c, est_c):          # [B,F,T] each
        return self.head(self.body(torch.stack([clean_c, est_c], dim=1))).squeeze(1)


def comp_mag(model, wave, c=0.3):
    return model.stft(wave).abs().clamp_min(1e-8) ** c   # [B,F,T]


def _pesq_one(pair):
    """Top-level so a spawned worker process can run it. None = PESQ failed (e.g. silence)."""
    ref, deg = pair
    try:
        return float(pesq_fn(SR, ref, deg, "wb"))
    except Exception:
        return None


def load_split(train_path, dev_path, clean_dir, noisy_dir):
    """Consume explicit flat WAV manifests; never silently invent a course split."""
    def read(path):
        names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"Empty or duplicate manifest: {path}")
        for name in names:
            if Path(name).name != name or not name.endswith('.wav'):
                raise ValueError(f"Expected flat WAV filename, got {name!r}")
            ci, ni = sf.info(clean_dir / name), sf.info(noisy_dir / name)
            if (ci.samplerate != SR or ni.samplerate != SR or ci.channels != 1
                    or ni.channels != 1 or ci.frames != ni.frames or ci.frames == 0):
                raise ValueError(f"Invalid format or unequal lengths: {name}")
        return names
    train, dev = read(train_path), read(dev_path)
    if set(train) & set(dev):
        raise ValueError("Train/development file overlap")
    if {n.split('_')[0] for n in train} & {n.split('_')[0] for n in dev}:
        raise ValueError("Train/development speaker overlap")
    return train, dev


def comp_spec_loss(est, ref, c=0.3, eps=1e-8):
    """Power-compressed magnitude + compressed real/imag MSE on complex spectra."""
    em = (est.real ** 2 + est.imag ** 2 + eps).sqrt()
    rm = (ref.real ** 2 + ref.imag ** 2 + eps).sqrt()
    return (F.mse_loss(em ** c, rm ** c)
            + F.mse_loss(est.real * em ** (c - 1), ref.real * rm ** (c - 1))
            + F.mse_loss(est.imag * em ** (c - 1), ref.imag * rm ** (c - 1)))



def sisdr_loss(est, ref):
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)

    target = (
        (est * ref).sum(-1, keepdim=True)
        / (ref.square().sum(-1, keepdim=True) + 1e-8)
    ) * ref

    noise = est - target

    ratio = (
        (target.square().sum(-1) + 1e-8)
        / (noise.square().sum(-1) + 1e-8)
    )

    return -torch.log10(ratio).mean()


def mrstft_loss(est, ref):
    loss = 0.0

    for n_fft in (256, 512, 1024):
        window = torch.hann_window(
            n_fft, device=est.device
        )

        em = torch.stft(
            est, n_fft, n_fft // 4,
            window=window, return_complex=True
        ).abs().clamp_min(1e-7)

        rm = torch.stft(
            ref, n_fft, n_fft // 4,
            window=window, return_complex=True
        ).abs().clamp_min(1e-7)

        loss = loss + (
            (em - rm).norm()
            / (rm.norm() + 1e-8)
            + F.l1_loss(em.log(), rm.log())
        )

    return loss / 3.0


def phase_loss(est, ref):
    weight = ref.abs().detach()
    cosine = (est * ref.conj()).real / (
        est.abs() * ref.abs() + 1e-8
    )
    return (
        weight * (1.0 - cosine.clamp(-1, 1))
    ).sum() / (weight.sum() + 1e-8)


def envelope_loss(est, ref):
    em = est.abs().clamp_min(1e-8).pow(0.3)
    rm = ref.abs().clamp_min(1e-8).pow(0.3)

    em = F.avg_pool1d(em, 5, stride=1, padding=2)
    rm = F.avg_pool1d(rm, 5, stride=1, padding=2)

    em = em - em.mean(dim=-1, keepdim=True)
    rm = rm - rm.mean(dim=-1, keepdim=True)

    sim = F.cosine_similarity(em, rm, dim=-1, eps=1e-6)
    weight = rm.square().mean(dim=-1).detach()

    return (
        weight * (1.0 - sim)
    ).sum() / (weight.sum() + 1e-8)


def training_loss(model, noisy, clean, a, return_wave=False):
    pred, target, est, cs = model.training_triplet(noisy, clean)
    loss = F.mse_loss(pred, target)

    if a.phase_weight > 0:
        loss = loss + a.phase_weight * phase_loss(est, cs)

    if a.envelope_weight > 0:
        loss = loss + a.envelope_weight * envelope_loss(est, cs)
    if a.spec_loss_weight > 0:
        loss = loss + a.spec_loss_weight * comp_spec_loss(est, cs)
    if return_wave or a.sisdr_weight > 0 or a.mrstft_weight > 0:
        wave = model.istft(est, noisy.shape[-1])

        if a.sisdr_weight > 0:
            loss = loss + a.sisdr_weight * sisdr_loss(
                wave, clean
            )

        if a.mrstft_weight > 0:
            loss = loss + a.mrstft_weight * mrstft_loss(
                wave, clean
            )

    if a.clean_loss_weight > 0:   # Austin's term, unchanged
        cp, ct = model.training_pair(clean, clean)
        loss = loss + a.clean_loss_weight * F.mse_loss(cp, ct)
    return (loss, wave) if return_wave else loss


class PairCrops(Dataset):
    """Same start index for noisy and clean. Shorter files are zero-padded together.
    Optional remix (train only): clean_i + noise_j at a random SNR, noise = noisy_j - clean_j."""

    def __init__(self, clean_dir, noisy_dir, names, lengths, crop, fixed,
                 remix_prob=0.0, snr_range=(0.0, 20.0)):
        self.cd, self.nd, self.names, self.lengths = clean_dir, noisy_dir, names, lengths
        self.crop, self.fixed = crop, fixed
        self.remix_prob, self.snr_range = remix_prob, snr_range

    def __len__(self):
        return len(self.names)

    def _crop(self, i):
        L, n = self.lengths[i], self.names[i]
        if L > self.crop:
            hi = L - self.crop + 1
            start = (i * 7919) % hi if self.fixed else int(torch.randint(0, hi, (1,)))
        else:
            start = 0
        stop = min(start + self.crop, L)
        y, _ = sf.read(self.cd / n, start=start, stop=stop, dtype="float32")
        x, _ = sf.read(self.nd / n, start=start, stop=stop, dtype="float32")
        return x, y

    def __getitem__(self, i):
        x, y = self._crop(i)
        if (not self.fixed) and self.remix_prob > 0 and float(torch.rand(1)) < self.remix_prob:
            j = int(torch.randint(0, len(self.names), (1,)))
            xj, yj = self._crop(j)
            noise = xj - yj
            noise = np.tile(noise, -(-len(y) // len(noise)))[:len(y)]
            snr = float(torch.empty(1).uniform_(*self.snr_range))
            py, pn = np.mean(y ** 2) + 1e-10, np.mean(noise ** 2) + 1e-10
            noise = noise * np.sqrt(py / (pn * 10 ** (snr / 10)))
            x = (y + noise).astype(np.float32)
            peak = float(max(np.abs(x).max(), np.abs(y).max()))
            if peak > 0.99:   # scale both so the clean/noisy relationship stays physical
                s = 0.99 / peak
                x, y = (x * s).astype(np.float32), (y * s).astype(np.float32)
        pad = self.crop - len(y)
        if pad > 0:
            y, x = np.pad(y, (0, pad)), np.pad(x, (0, pad))
        return torch.from_numpy(x), torch.from_numpy(y)


def si_sdr(est, ref, eps=1e-8):
    est = est.astype(np.float64) - est.mean()
    ref = ref.astype(np.float64) - ref.mean()
    a = (est @ ref) / (ref @ ref + 1e-12)
    t = a * ref
    r = est - t
    return 10 * np.log10((t @ t + eps) / (r @ r + eps))


def save_safetensors(model, path):
    # LSTM params can be views of one cuDNN buffer; safetensors refuses shared storage.
    sd = {k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(path))


def main():
    a = get_args()
    if a.clean_loss_weight < 0 or not np.isfinite(a.clean_loss_weight):
        raise ValueError("clean-loss-weight must be finite and nonnegative")
    if a.spec_loss_weight < 0 or not np.isfinite(a.spec_loss_weight):
        raise ValueError("spec-loss-weight must be finite and nonnegative")
    if not 0.0 <= a.remix_prob <= 1.0:
        raise ValueError("remix-prob must be in [0,1]")
    if a.batch_size < 2 or a.crop_sec * SR <= 256 or a.epochs < 1:
        raise ValueError("Use batch-size >=2, crop >256 samples, and epochs >=1")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise ValueError("Use a new output directory or explicitly --resume")
    if a.resume and not (out / 'last.pt').exists():
        raise ValueError("Cannot resume without last.pt")
    if a.resume:
        previous = json.loads((out / 'config.json').read_text())
        for key in ('clean_loss_weight', 'spec_loss_weight', 'remix_prob', 'select',
                    'cosine', 'batch_size', 'crop_sec', 'lr', 'seed'):
            if previous.get(key) != getattr(a, key):
                raise ValueError(f"Resume configuration changed: {key}")
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, a.cli_dir)
    from submission.model import build_enhancer
    source = Path(a.cli_dir) / 'submission/model.py'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if a.resume and previous.get('source_sha256') != source_hash:
        raise ValueError('Model source changed since this run began')
    shutil.copy(source, out / 'model_source.py')

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    root = Path(a.data_root)
    cd, nd = root / "clean_trainset_28spk_wav", root / "noisy_trainset_28spk_wav"
    tr_names, dv_names = load_split(a.train_manifest, a.dev_manifest, cd, nd)
    if a.limit_files:
        tr_names = tr_names[:a.limit_files]
    if len(tr_names) < a.batch_size:
        raise ValueError("Training split must contain at least one complete batch")
    names = tr_names + dv_names
    speakers = sorted({n.split('_')[0] for n in names})
    dev_spk = sorted({n.split('_')[0] for n in dv_names})
    if a.resume:
        for filename, values in [('train_files.txt', tr_names), ('dev_files.txt', dv_names)]:
            if (out / filename).read_text().splitlines() != values:
                raise ValueError(f"Resume manifest changed: {filename}")
    (out / "dev_speakers.txt").write_text("\n".join(dev_spk) + "\n")
    (out / "train_files.txt").write_text("\n".join(tr_names) + "\n")
    (out / "dev_files.txt").write_text("\n".join(dv_names) + "\n")
    print(f"speakers {len(speakers)}, dev {dev_spk}, train files {len(tr_names)}, dev files {len(dv_names)}", flush=True)

    # ---- file lengths (cached: sf.info over network FS is slow)
    lens = {n: sf.info(cd / n).frames for n in names}
    crop = int(a.crop_sec * SR)

    tr_ds = PairCrops(cd, nd, tr_names, [lens[n] for n in tr_names], crop, fixed=False,
                      remix_prob=a.remix_prob, snr_range=tuple(a.remix_snr))
    dv_ds = PairCrops(cd, nd, dv_names, [lens[n] for n in dv_names], crop, fixed=True)
    g = torch.Generator(); g.manual_seed(a.seed)
    tr_dl = DataLoader(tr_ds, a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                       generator=g, pin_memory=True, persistent_workers=a.workers > 0)
    dv_dl = DataLoader(dv_ds, 16, shuffle=False, num_workers=a.workers)

    # ---- export dev set in the CLI's layout, so the OFFICIAL enhance/evaluate/score can be run on it
    for sub, src in (("noisy", nd), ("clean", cd)):
        d = out / "dev" / sub; d.mkdir(parents=True, exist_ok=True)
        for n in dv_names:
            shutil.copy(src / n, d / n)

    if a.build_replay_cache:
        assert a.replay_v1 and a.init_from

        build_replay(
            tr_ds,
            build_enhancer,
            [a.replay_v1, a.init_from],
            a.build_replay_cache,
            dev,
            pesq_fn,
            comp_mag,
            count=a.replay_count
        )

        return

    model = build_enhancer(SR).to(dev)
    assert a.batch_size > model.groups, "batch size must exceed num_groups_in_drop_band"
    if a.init_from and not a.resume:
        model.load_state_dict(load_file(a.init_from), strict=True)
        print(f"initialized from {a.init_from}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    use_d = a.metric_weight > 0
    if use_d:
        disc = MetricDiscriminator().to(dev)
        d_opt = torch.optim.Adam(disc.parameters(), lr=a.d_lr)
        if a.init_disc_from and not a.resume:
            dc = torch.load(
                a.init_disc_from,
                map_location="cpu",
                weights_only=False
            )
            disc.load_state_dict(dc["disc"], strict=True)
            del dc
            print("Loaded pretrained metric discriminator", flush=True)
        pool = ProcessPoolExecutor(a.pesq_workers, mp_context=mp.get_context("spawn"))
        metric_len = int(a.metric_sec * SR)
        print(f"metric discriminator on: weight {a.metric_weight}, "
              f"{sum(p.numel() for p in disc.parameters())/1e6:.3f}M params (training only)", flush=True)
    replay_data = None
    replay_rng = random.Random(a.seed + 90001)

    if a.replay_cache:
        assert use_d, "Replay requires MetricGAN"

        replay_data = torch.load(
            a.replay_cache,
            map_location="cpu",
            weights_only=True
        )

        assert len(replay_data["target"]) > 0
        assert replay_data["clean"].shape == replay_data["est"].shape

        print(
            f"Loaded {len(replay_data['target'])} replay examples",
            flush=True
        )

    gstep = 0
    n_params = sum(p.numel() for p in model.parameters())
    (out / "config.json").write_text(json.dumps({**vars(a), "dev_speakers": dev_spk,
                                                 "n_params": n_params,
                                                 "source_sha256": source_hash}, indent=2, default=str))
    print(f"params {n_params/1e6:.3f}M, device {dev}", flush=True)

    start_epoch, best = 0, float("inf")
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        gstep = ck.get("gstep", 0)
        if use_d and "disc" in ck:
            disc.load_state_dict(ck["disc"]); d_opt.load_state_dict(ck["d_opt"])
        if 'torch_rng' in ck:
            torch.set_rng_state(ck['torch_rng'].cpu())
            g.set_state(ck['loader_rng'].cpu())
            if dev.type == 'cuda' and ck.get('cuda_rng') is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in ck['cuda_rng']])
        print(f"resumed from epoch {start_epoch}", flush=True)

    dev_full = dv_names[:: max(1, len(dv_names) // max(1, a.dev_full_n))][: a.dev_full_n]
    log = open(out / "log.txt", "a")

    for epoch in range(start_epoch, a.epochs):
        t0 = time.time()
        if a.cosine:
            for gp in opt.param_groups:
                gp["lr"] = a.lr * 0.5 * (1 + math.cos(math.pi * epoch / a.epochs))
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        replay_hits = 0
        model.train()
        tot, nb = 0.0, 0
        d_tot, g_tot, pq_true, pq_err, n_d = 0.0, 0.0, [], [], 0
        if use_d:
            disc.train()
        for step, (x, y) in enumerate(tr_dl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if use_d:
                loss, wave = training_loss(
                    model, x, y, a, return_wave=True
                )
            else:
                loss = training_loss(model, x, y, a)

            if use_d:   # ---- generator side of the metric loss
                xm, ym = x[:, :metric_len], y[:, :metric_len]
                est = wave[:, :metric_len]                                  # full band, with grad
                est_np, ym_np = est.detach().cpu().numpy(), ym.cpu().numpy()
                futs = [pool.submit(_pesq_one, (ym_np[i], est_np[i])) for i in range(len(est_np))]
                cln_c, est_c = comp_mag(model, ym), comp_mag(model, est)
                if gstep >= a.d_warmup:
                    g_metric = F.mse_loss(disc(cln_c, est_c), torch.ones(len(est), device=dev))
                    loss = loss + a.metric_weight * g_metric
                    g_tot += g_metric.item()

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip, error_if_nonfinite=True)
            opt.step()

            if dev.type == "cuda":
                peak_gib = torch.cuda.max_memory_allocated() / 2**30
                if peak_gib > 32:
                    raise RuntimeError(
                        f"Memory limit exceeded: {peak_gib:.2f} GiB"
                    )
            tot += loss.item(); nb += 1

            if use_d:   # ---- discriminator step: learn to predict the real PESQ
                raw = [f.result() for f in futs]
                ok = [i for i, s in enumerate(raw) if s is not None]
                d_pred_c = disc(cln_c.detach(), cln_c.detach())
                d_loss = F.mse_loss(d_pred_c, torch.ones_like(d_pred_c))      # clean vs clean -> 1
                if ok:
                    tgt = torch.tensor([min(max((raw[i] - 1) / 3.5, 0.0), 1.0) for i in ok],
                                       device=dev)
                    dc = cln_c.detach()[ok]
                    de = est_c.detach()[ok]

                    current_n = len(ok)

                    if (
                        replay_data is not None
                        and gstep % 2 == 1
                        and len(ok) >= 2
                    ):
                        j = replay_rng.randrange(
                            len(replay_data["target"])
                        )

                        rc = replay_data["clean"][j:j+1].to(
                            device=dev, dtype=dc.dtype
                        )

                        re = replay_data["est"][j:j+1].to(
                            device=dev, dtype=de.dtype
                        )

                        rt = replay_data["target"][j:j+1].to(
                            device=dev, dtype=tgt.dtype
                        )

                        dc = torch.cat([dc[:-1], rc], dim=0)
                        de = torch.cat([de[:-1], re], dim=0)
                        tgt = torch.cat([tgt[:-1], rt], dim=0)

                        current_n -= 1
                        replay_hits += 1

                    d_pred_e = disc(dc, de)

                    d_loss = d_loss + F.mse_loss(
                        d_pred_e, tgt
                    )

                    pq_true += [raw[i] for i in ok]

                    pq_err += (
                        d_pred_e[:current_n].detach()
                        - tgt[:current_n]
                    ).abs().mul(3.5).tolist()

                d_opt.zero_grad(set_to_none=True)
                d_loss.backward()
                d_opt.step()
                d_tot += d_loss.item(); n_d += 1
            if dev.type == "cuda":
                peak_gib = torch.cuda.max_memory_allocated() / 2**30
                if peak_gib > 32:
                    raise RuntimeError(
                        f"Memory limit exceeded: {peak_gib:.2f} GiB"
                    )
            gstep += 1
            if step % 100 == 0:
                print(f"  ep {epoch} step {step}/{len(tr_dl)} loss {loss.item():.4f}", flush=True)
        tr_loss = tot / max(nb, 1)

        # ---- dev: fixed crops loss + full-utterance SI-SDR / PESQ / STOI / peak
        model.eval()
        with torch.no_grad():
            s, n = 0.0, 0
            for x, y in dv_dl:
                x, y = x.to(dev), y.to(dev)
                pred, tgt = model.training_pair(x, y)
                s += F.mse_loss(pred, tgt, reduction="sum").item(); n += pred.numel()
            dv_loss = s / n
            sd_in, sd_out, peak, pq, st = [], [], 0.0, [], []
            for nme in dev_full:
                yy, _ = sf.read(cd / nme, dtype="float32"); xx, _ = sf.read(nd / nme, dtype="float32")
                en = model.enhance(torch.from_numpy(xx)[None].to(dev), SR)[0].cpu().numpy()
                sd_in.append(si_sdr(xx, yy)); sd_out.append(si_sdr(en, yy))
                peak = max(peak, float(np.abs(en).max()))
                try:
                    pq.append(pesq_fn(SR, yy, en, "wb")); st.append(stoi_fn(yy, en, SR))
                except Exception:
                    pass
        m_pq = float(np.mean(pq)) if pq else 1.0
        m_st = float(np.mean(st)) if st else 0.0

        def quality_score(p, st, sd):
            return (
                0.4 * np.mean(np.clip((np.asarray(p)-1)/3.5, 0, 1))
                + 0.3 * np.mean(np.clip(st, 0, 1))
                + 0.3 * np.mean(np.clip(
                    (np.asarray(sd)+10)/40, 0, 1
                ))
            )

        A_dev = quality_score(pq, st, sd_out)

        cpq, cst, csd = [], [], []

        with torch.no_grad():
            for nme in dev_full:
                yy, _ = sf.read(cd / nme, dtype="float32")

                en = model.enhance(
                    torch.from_numpy(yy)[None].to(dev), SR
                )[0].cpu().numpy()

                cpq.append(pesq_fn(SR, yy, en, "wb"))
                cst.append(stoi_fn(yy, en, SR))
                csd.append(si_sdr(en, yy))

        A_clean = quality_score(cpq, cst, csd)
        composite = 100 * (0.85*A_dev + 0.15*A_clean)

        print(
            f"Composite validation: {composite:.4f} "
            f"noisy={A_dev:.4f} clean={A_clean:.4f}",
            flush=True
        )

        mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
        line = (f"epoch {epoch} train {tr_loss:.4f} dev {dv_loss:.4f} "
                f"dev_SISDR noisy {np.mean(sd_in):.2f} -> enh {np.mean(sd_out):.2f} dB "
                f"pesq {m_pq:.3f} stoi {m_st:.4f} A_dev {A_dev:.4f} "
                f"lr {opt.param_groups[0]['lr']:.2e} peak {peak:.3f} mem {mem:.1f}GiB "
                f"time {time.time()-t0:.0f}s")
        if use_d:   # D diagnostics the handout asks for: true train PESQ and D's error
            line += (f" | D loss {d_tot/max(n_d,1):.4f} G_metric {g_tot/max(n_d,1):.4f} "
                     f"train_pesq {np.mean(pq_true) if pq_true else 0:.3f} "
                     f"D_abs_err {np.mean(pq_err) if pq_err else 0:.3f}")
        if replay_data is not None:
            line += f" | replay_hits {replay_hits}"

        print(line, flush=True); log.write(line + "\\n"); log.flush()

        crit = dv_loss if a.select == "loss" else -composite
        if crit < best:
            best = crit
            save_safetensors(model, out / "best.safetensors")
            digest = hashlib.sha256((out / 'best.safetensors').read_bytes()).hexdigest()
            (out / 'checkpoint.sha256').write_text(f'{digest}  best.safetensors\n')
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch, "best": best, "gstep": gstep,
                    **({"disc": disc.state_dict(), "d_opt": d_opt.state_dict()} if use_d else {}),
                    "torch_rng": torch.get_rng_state(), "loader_rng": g.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == 'cuda' else None},
                   out / "last.pt")
    print("done. best", best)


if __name__ == "__main__":
    main()