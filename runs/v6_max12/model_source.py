import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class DenseBlock(nn.Module):
    def __init__(self, channels, depth=4):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(depth):
            d = 2 ** i
            self.layers.append(nn.Sequential(
                nn.Conv2d(channels * (i + 1), channels,
                          (3, 3), dilation=(1, d),
                          padding=(1, d)),
                nn.GroupNorm(8, channels),
                nn.PReLU(channels)
            ))

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            features.append(layer(torch.cat(features, dim=1)))
        return features[-1] + x


class AttentionBlock(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, heads, batch_first=True
        )

        self.conv = nn.Conv1d(
            dim, dim, 15,
            padding=7, groups=dim
        )

        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        z = self.norm1(x)
        x = x + self.attn(
            z, z, z, need_weights=False
        )[0]

        x = x + self.conv(
            x.transpose(1, 2)
        ).transpose(1, 2)

        return x + self.ff(self.norm2(x))


class DualPathBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.time = AttentionBlock(channels)
        self.freq = AttentionBlock(channels)

    def forward(self, x):
        b, c, f, t = x.shape

        z = x.permute(0, 2, 3, 1)
        z = self.time(z.reshape(b * f, t, c))

        z = z.reshape(b, f, t, c)
        z = z.permute(0, 2, 1, 3)
        z = self.freq(z.reshape(b * t, f, c))

        z = z.reshape(b, t, f, c)
        return z.permute(0, 3, 2, 1).contiguous()


class NextGen(nn.Module):
    def __init__(self, sample_rate=16000,
                 channels=96, blocks=6, residual_filter=False,
                 filter_mode="time3", encoder_skip=False):
        super().__init__()

        if sample_rate != 16000:
            raise ValueError("Expected 16 kHz")

        self.n_fft = 512
        self.hop = 128
        self.groups = 1

        self.register_buffer(
            "window", torch.hann_window(self.n_fft)
        )

        self.encoder = nn.Sequential(
            nn.Conv2d(3, channels, 1),
            nn.GroupNorm(8, channels),
            nn.PReLU(channels),
            DenseBlock(channels),
            nn.Conv2d(
                channels, channels, (5, 3),
                stride=(4, 1), padding=(2, 1)
            )
        )

        self.backbone = nn.Sequential(*[
            DualPathBlock(channels)
            for _ in range(blocks)
        ])

        self.mag_decoder = nn.Sequential(
            DenseBlock(channels, 3),
            nn.Conv2d(channels, 1, 1)
        )

        self.phase_decoder = nn.Sequential(
            DenseBlock(channels, 3),
            nn.Conv2d(channels, 1, 1)
        )

        for decoder in (
            self.mag_decoder, self.phase_decoder
        ):
            nn.init.zeros_(decoder[-1].weight)
            nn.init.zeros_(decoder[-1].bias)

        modes = {
            "time3": [(0, -1), (0, 0), (0, 1)],
            "time5": [(0, -2), (0, -1), (0, 0),
                      (0, 1), (0, 2)],
            "tf9": [(df, dt)
                    for df in (-1, 0, 1)
                    for dt in (-1, 0, 1)],
            "tf25": [(df, dt)
                     for df in range(-2, 3)
                     for dt in range(-2, 3)]
        }

        self.offsets = modes[filter_mode]
        self.n_taps = len(self.offsets)
        self.skip_proj = None

        if encoder_skip:
            self.skip_proj = nn.Conv2d(
                channels, channels, 1
            )
            nn.init.zeros_(self.skip_proj.weight)
            nn.init.zeros_(self.skip_proj.bias)

        self.residual_head = None

        if residual_filter:
            self.residual_head = nn.Conv2d(channels, 2 * self.n_taps, 1)
            nn.init.zeros_(self.residual_head.weight)
            nn.init.zeros_(self.residual_head.bias)

    def stft(self, wave):
        return torch.stft(
            wave, self.n_fft, self.hop,
            window=self.window,
            return_complex=True,
            pad_mode="constant"
        )

    def istft(self, spec, length):
        return torch.istft(
            spec, self.n_fft, self.hop,
            window=self.window, length=length
        )

    def estimate(self, spec):
        mag = spec.abs().clamp_min(1e-8)
        phase = torch.angle(spec)
        cmag = mag.pow(0.3)

        x = torch.stack([
            cmag,
            cmag * torch.cos(phase),
            cmag * torch.sin(phase)
        ], dim=1)

        efficient = self.training and torch.is_grad_enabled()

        def run(module, inp):
            if efficient:
                return checkpoint(
                    module, inp, use_reentrant=False
                )
            return module(inp)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=efficient and x.is_cuda
        ):
            skip = None

            if self.skip_proj is not None:
                for layer in list(self.encoder)[:-1]:
                    x = run(layer, x)

                skip = x
                x = run(self.encoder[-1], x)
            else:
                x = run(self.encoder, x)

            for block in self.backbone:
                x = run(block, x)

            x = F.interpolate(
                x, size=spec.shape[-2:],
                mode="bilinear", align_corners=False
            )

            if skip is not None:
                x = x + run(self.skip_proj, skip)

            mag_logits = run(self.mag_decoder, x)
            phase_logits = run(self.phase_decoder, x)

            residual_logits = None
            if self.residual_head is not None:
                residual_logits = self.residual_head(x)

        gain = torch.exp(
            2.5 * torch.tanh(
                mag_logits.float().squeeze(1)
            )
        )

        phase_delta = torch.pi * torch.tanh(
            phase_logits.float().squeeze(1)
        )

        enhanced_mag = mag * gain
        enhanced_phase = phase + phase_delta

        enhanced = torch.complex(
            enhanced_mag * torch.cos(enhanced_phase),
            enhanced_mag * torch.sin(enhanced_phase)
        )

        if residual_logits is not None:
            r = residual_logits.float()

            k = self.n_taps

            coeff = torch.complex(
                r[:, :k], r[:, k:]
            )

            pf = max(abs(df) for df, dt in self.offsets)
            pt = max(abs(dt) for df, dt in self.offsets)

            padded = F.pad(spec, (pt, pt, pf, pf))
            f, t = spec.shape[-2:]

            neighbors = torch.stack([
                padded[
                    ...,
                    pf+df:pf+df+f,
                    pt+dt:pt+dt+t
                ]
                for df, dt in self.offsets
            ], dim=1)

            enhanced = enhanced + (
                coeff * neighbors
            ).sum(dim=1)

        return enhanced

    def forward(self, wave):
        return self.istft(
            self.estimate(self.stft(wave)),
            wave.shape[-1]
        )

    def compressed(self, spec):
        mag = spec.abs().clamp_min(1e-8)
        z = spec * mag.pow(-0.7)
        return torch.stack([z.real, z.imag], dim=1)

    def training_triplet(self, noisy, clean):
        est = self.estimate(self.stft(noisy))
        ref = self.stft(clean)

        return (
            self.compressed(est),
            self.compressed(ref),
            est,
            ref
        )

    def training_pair(self, noisy, clean):
        pred, target, _, _ = self.training_triplet(
            noisy, clean
        )
        return pred, target

    @torch.no_grad()
    def enhance(self, waveform, sample_rate):
        if sample_rate != 16000:
            raise ValueError("Expected 16 kHz")
        return self.forward(waveform)


ARCH: dict = {'residual_filter': True, 'filter_mode': 'tf25', 'blocks': 48, 'encoder_skip': True}


def build_enhancer(sample_rate):
    return NextGen(sample_rate=sample_rate, **ARCH)
