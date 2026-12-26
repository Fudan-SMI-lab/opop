from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

if _HAS_TRITON:
    _ERF = getattr(tl.math, "erf", None)
    if _ERF is None:
        _ERF = tl.erf
    _GELU = 0.7071067811865476

    @triton.jit
    def _spectral_contract_kernel(
        Xp, Wp, Yp,
        N1: tl.constexpr, N2: tl.constexpr, S3: tl.constexpr,
        I_CH: tl.constexpr, O_CH: tl.constexpr,
        J1: tl.constexpr, J2: tl.constexpr, K3: tl.constexpr,
        H1: tl.constexpr, H2: tl.constexpr,
        ROWS: tl.constexpr, J3P: tl.constexpr,
    ):
        pidj = tl.program_id(1)
        pidb = tl.program_id(0)
        j1 = pidj // J2
        j2 = pidj % J2
        s1 = j1 + tl.where(j1 < H1, N1 - H1, -H1)
        s2 = j2 + tl.where(j2 < H2, N2 - H2, -H2)
        r = tl.arange(0, ROWS)
        BPG = ROWS // O_CH
        b = pidb * BPG + r // O_CH
        o = r % O_CH
        j3 = tl.arange(0, J3P)
        m3 = (j3 < K3)[None, :]
        S23 = N2 * S3
        S123 = N1 * N2 * S3
        xbase = b * (I_CH * S123) + s1 * S23 + s2 * S3
        wbase0 = pidj * (I_CH * O_CH * K3)
        ybase = b * (O_CH * S123) + o * S123 + s1 * S23 + s2 * S3
        acc_re = tl.zeros([ROWS, J3P], dtype=tl.float32)
        acc_im = tl.zeros([ROWS, J3P], dtype=tl.float32)
        xb2 = xbase[:, None]
        yb2 = ybase[:, None]
        j3r = j3[None, :]
        for i in tl.range(0, I_CH):
            xr = tl.load(Xp + (xb2 + i * S123 + j3r) * 2, mask=m3, other=0.0)
            xi = tl.load(Xp + (xb2 + i * S123 + j3r) * 2 + 1, mask=m3, other=0.0)
            wb = wbase0 + i * (O_CH * K3) + o * K3
            wr = tl.load(Wp + (wb[:, None] + j3r) * 2, mask=m3, other=0.0)
            wi = tl.load(Wp + (wb[:, None] + j3r) * 2 + 1, mask=m3, other=0.0)
            acc_re += xr * wr - xi * wi
            acc_im += xr * wi + xi * wr
        tl.store(Yp + (yb2 + j3r) * 2, acc_re, mask=m3)
        tl.store(Yp + (yb2 + j3r) * 2 + 1, acc_im, mask=m3)

    @triton.jit
    def _lift_kernel(
        x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
        S: tl.constexpr, CIN: tl.constexpr, CINP: tl.constexpr,
        CH: tl.constexpr, COUT: tl.constexpr, T: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t0 = pid * T
        b = t0 // S
        tt = (t0 % S) + tl.arange(0, T)
        kk = tl.arange(0, CINP)
        mk = kk < CIN
        xt = tl.load(x_ptr + (b * CIN + kk[:, None]) * S + tt[None, :], mask=mk[:, None], other=0.0)
        mm = tl.arange(0, CH)
        w1 = tl.load(w1_ptr + mm[:, None] * CIN + kk[None, :], mask=mk[None, :], other=0.0)
        b1 = tl.load(b1_ptr + mm)
        h = tl.dot(w1, xt, input_precision="ieee") + b1[:, None]
        h = 0.5 * h * (1.0 + _ERF(h * 0.7071067811865476))
        nn = tl.arange(0, COUT)
        w2 = tl.load(w2_ptr + nn[:, None] * CH + mm[None, :])
        b2 = tl.load(b2_ptr + nn)
        o = tl.dot(w2, h, input_precision="ieee") + b2[:, None]
        tl.store(out_ptr + (b * COUT + nn[:, None]) * S + tt[None, :], o)

    @triton.jit
    def _block_epilogue_kernel(
        spec_ptr, x_ptr, wsk_ptr, bias_ptr, out_ptr,
        S: tl.constexpr, C: tl.constexpr, CT: tl.constexpr, T: tl.constexpr,
        DO_GELU: tl.constexpr,
    ):
        pidt = tl.program_id(1)
        pidc = tl.program_id(0)
        t0 = pidt * T
        b = t0 // S
        tt = (t0 % S) + tl.arange(0, T)
        cc = pidc * CT + tl.arange(0, CT)
        kk = tl.arange(0, C)
        spec = tl.load(spec_ptr + (b * C + cc[:, None]) * S + tt[None, :])
        xt = tl.load(x_ptr + (b * C + kk[:, None]) * S + tt[None, :])
        wsk = tl.load(wsk_ptr + cc[:, None] * C + kk[None, :])
        sk = tl.dot(wsk, xt, input_precision="ieee")
        bv = tl.load(bias_ptr + cc)
        v = spec + sk + bv[:, None]
        if DO_GELU:
            v = 0.5 * v * (1.0 + _ERF(v * 0.7071067811865476))
        tl.store(out_ptr + (b * C + cc[:, None]) * S + tt[None, :], v)

    @triton.jit
    def _mlp_epilogue_kernel(
        h_ptr, x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, sgw_ptr, out_ptr,
        S: tl.constexpr, C: tl.constexpr, CH: tl.constexpr, T: tl.constexpr,
        DO_GELU: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t0 = pid * T
        b = t0 // S
        tt = (t0 % S) + tl.arange(0, T)
        cc = tl.arange(0, C)
        ht = tl.load(h_ptr + (b * C + cc[:, None]) * S + tt[None, :])
        xt = tl.load(x_ptr + (b * C + cc[:, None]) * S + tt[None, :])
        hh = tl.arange(0, CH)
        w1 = tl.load(w1_ptr + hh[:, None] * C + cc[None, :])
        b1 = tl.load(b1_ptr + hh)
        z = tl.dot(w1, ht, input_precision="ieee") + b1[:, None]
        z = 0.5 * z * (1.0 + _ERF(z * 0.7071067811865476))
        w2 = tl.load(w2_ptr + cc[:, None] * CH + hh[None, :])
        b2 = tl.load(b2_ptr + cc)
        sg = tl.load(sgw_ptr + cc)
        o = tl.dot(w2, z, input_precision="ieee") + b2[:, None] + sg[:, None] * xt
        if DO_GELU:
            o = 0.5 * o * (1.0 + _ERF(o * 0.7071067811865476))
        tl.store(out_ptr + (b * C + cc[:, None]) * S + tt[None, :], o)

    @triton.jit
    def _proj_kernel(
        x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
        S: tl.constexpr, C: tl.constexpr, CH: tl.constexpr,
        COUT: tl.constexpr, COUTP: tl.constexpr, T: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t0 = pid * T
        b = t0 // S
        tt = (t0 % S) + tl.arange(0, T)
        cc = tl.arange(0, C)
        xt = tl.load(x_ptr + (b * C + cc[:, None]) * S + tt[None, :])
        hh = tl.arange(0, CH)
        w1 = tl.load(w1_ptr + hh[:, None] * C + cc[None, :])
        b1 = tl.load(b1_ptr + hh)
        h = tl.dot(w1, xt, input_precision="ieee") + b1[:, None]
        h = 0.5 * h * (1.0 + _ERF(h * 0.7071067811865476))
        nn = tl.arange(0, COUTP)
        mn = nn < COUT
        w2 = tl.load(w2_ptr + nn[:, None] * CH + hh[None, :], mask=mn[:, None], other=0.0)
        b2 = tl.load(b2_ptr + nn, mask=mn, other=0.0)
        o = tl.dot(w2, h, input_precision="ieee") + b2[:, None]
        tl.store(out_ptr + (b * COUT + nn[:, None]) * S + tt[None, :], o, mask=mn[:, None])


class _FnoPlan:
    def __init__(self, model, example, resources):
        self.model = model
        self.device = example.device
        self.resources = resources
        self.graph = None
        self.ready = False
        self.use_triton = False
        self.mode = "torch"
        self._key = None
        resources.register(self.cleanup, label="fno-fused-plan")
        self._setup(example)

    def _setup(self, example):
        model = self.model
        dev = self.device
        B, C, G = example.shape[0], example.shape[1], example.shape[2]
        blocks = model.fno_blocks
        n_layers = int(model.n_layers)
        Hc = int(blocks.convs[0].in_channels)
        S = G * G * G
        self.B, self.C, self.G, self.Hc, self.S, self.n_layers = B, C, G, Hc, S, n_layers
        self.spec_norm = getattr(blocks.convs[0], "fft_norm", "forward")
        conv0 = blocks.convs[0]
        w0 = conv0.weight.to_tensor() if not torch.is_tensor(conv0.weight) else conv0.weight
        I_CH, O_CH, J1, J2, K3 = w0.shape
        S3 = G // 2 + 1
        self.I_CH, self.O_CH, self.J1, self.J2, self.K3 = I_CH, O_CH, J1, J2, K3
        self.N1, self.N2, self.S3 = G, G, S3
        self.wl = []
        self.spec_bias = []
        self.skip_w = []
        self.mlp_w1, self.mlp_b1, self.mlp_w2, self.mlp_b2 = [], [], [], []
        self.sgw = []
        watched = []
        for l in range(n_layers):
            conv = blocks.convs[l]
            w = conv.weight.to_tensor() if not torch.is_tensor(conv.weight) else conv.weight
            self.wl.append(w.permute(2, 3, 0, 1, 4).contiguous())
            self.spec_bias.append(conv.bias.detach().reshape(-1).contiguous().clone() if conv.bias is not None else None)
            self.skip_w.append(blocks.fno_skips[l].conv.weight.detach().squeeze(-1).contiguous())
            mlp = blocks.channel_mlp[l]
            self.mlp_w1.append(mlp.fcs[0].weight.detach().squeeze(-1).contiguous())
            self.mlp_b1.append(mlp.fcs[0].bias.detach().contiguous())
            self.mlp_w2.append(mlp.fcs[1].weight.detach().squeeze(-1).contiguous())
            self.mlp_b2.append(mlp.fcs[1].bias.detach().contiguous())
            self.sgw.append(blocks.channel_mlp_skips[l].weight.detach().reshape(-1).contiguous())
            watched.append((w, blocks.fno_skips[l].conv.weight,
                            blocks.channel_mlp[l].fcs[0].weight, model.lifting.fcs[0].weight))
        self.watch_ptrs = tuple(watched)
        lift = model.lifting
        self.lift_w1 = lift.fcs[0].weight.detach().squeeze(-1).contiguous()
        self.lift_b1 = lift.fcs[0].bias.detach().contiguous()
        self.lift_w2 = lift.fcs[1].weight.detach().squeeze(-1).contiguous()
        self.lift_b2 = lift.fcs[1].bias.detach().contiguous()
        proj = model.projection
        self.proj_w1 = proj.fcs[0].weight.detach().squeeze(-1).contiguous()
        self.proj_b1 = proj.fcs[0].bias.detach().contiguous()
        self.proj_w2 = proj.fcs[1].weight.detach().squeeze(-1).contiguous()
        self.proj_b2 = proj.fcs[1].bias.detach().contiguous()
        self.bmm_w = {}
        for name, w in (("lift1", self.lift_w1), ("lift2", self.lift_w2),
                        ("proj1", self.proj_w1), ("proj2", self.proj_w2)):
            oc, ic = w.shape
            self.bmm_w[name] = w.unsqueeze(0).expand(B, oc, ic).contiguous()
        for l in range(n_layers):
            for tag, w in (("sk", self.skip_w[l]), ("m1", self.mlp_w1[l]), ("m2", self.mlp_w2[l])):
                oc, ic = w.shape
                self.bmm_w[(l, tag)] = w.unsqueeze(0).expand(B, oc, ic).contiguous()

        half1, half2 = J1 // 2, J2 // 2
        rows = [(a + (G - half1) if a < half1 else a - half1) * G
                + (c + (G - half2) if c < half2 else c - half2)
                for a in range(J1) for c in range(J2)]
        self._rows = torch.tensor(rows, device=dev, dtype=torch.long)
        self._idx1 = torch.tensor([(a + (G - half1) if a < half1 else a - half1) for a in range(J1)], device=dev, dtype=torch.long)
        self._idx2 = torch.tensor([(c + (G - half2) if c < half2 else c - half2) for c in range(J2)], device=dev, dtype=torch.long)

        self.static_in = torch.zeros(B, C + 3, G, G, G, device=dev, dtype=torch.float32)
        with torch.no_grad():
            emb_out = model.positional_embedding(torch.zeros(B, C, G, G, G, device=dev))
        self.static_in[:, C:] = emb_out[:, C:]
        self.Yf = [torch.zeros(B, O_CH, G, G, S3, device=dev, dtype=torch.complex64) for _ in range(n_layers)]
        self.skip_buf = torch.empty(B, Hc, S, device=dev, dtype=torch.float32)
        self.epi = torch.empty(B, Hc, S, device=dev, dtype=torch.float32)
        self.m32 = torch.empty(B, self.mlp_w1[0].shape[0], S, device=dev, dtype=torch.float32)
        self.m64 = torch.empty(B, Hc, S, device=dev, dtype=torch.float32)
        self.lift_h = torch.empty(B, self.lift_w1.shape[0], S, device=dev, dtype=torch.float32)
        self.lift_x = torch.empty(B, Hc, S, device=dev, dtype=torch.float32)
        self.proj_h = torch.empty(B, self.proj_w1.shape[0], S, device=dev, dtype=torch.float32)
        self.out_flat = torch.empty(B, self.proj_w2.shape[0], S, device=dev, dtype=torch.float32)
        self.xa = torch.empty(B, Hc, S, device=dev, dtype=torch.float32)
        self.xb = torch.empty(B, Hc, S, device=dev, dtype=torch.float32)
        self.out_shape = (B, self.proj_w2.shape[0], G, G, G)

        if dev.type == "cuda" and _HAS_TRITON and S % 32 == 0 \
                and O_CH <= 128 and 128 % O_CH == 0 and (B * O_CH) % 128 == 0 and K3 <= 16:
            self.use_triton = True
            self._try_capture()
        else:
            self.mode = "torch"
        self.ready = True

    def _lift_grid(self):
        return (self.B * self.S // 32,)

    def _run_fast(self):
        B, G, S, Hc, n_layers = self.B, self.G, self.S, self.Hc, self.n_layers
        T = 32
        grid = (B * S // T,)
        _lift_kernel[grid](self.static_in, self.lift_w1, self.lift_b1, self.lift_w2, self.lift_b2,
                           self.lift_x, S=S, CIN=self.C + 3, CINP=16, CH=self.lift_w1.shape[0],
                           COUT=Hc, T=T, num_warps=4)
        src = self.lift_x
        for l in range(n_layers):
            x_in = src
            do_gelu = l < n_layers - 1
            x5 = x_in.view(B, Hc, G, G, G)
            Xf = torch.fft.rfftn(x5, dim=(-3, -2, -1), norm=self.spec_norm)
            Yf = self.Yf[l]
            Xf32 = Xf.view(torch.float32).reshape(-1)
            Wp32 = self.wl[l].view(torch.float32).reshape(-1)
            Yf32 = Yf.view(torch.float32).reshape(-1)
            _spectral_contract_kernel[((B * self.O_CH) // 128, self.J1 * self.J2)](
                Xf32, Wp32, Yf32,
                N1=self.N1, N2=self.N2, S3=self.S3,
                I_CH=self.I_CH, O_CH=self.O_CH,
                J1=self.J1, J2=self.J2, K3=self.K3,
                H1=self.J1 // 2, H2=self.J2 // 2,
                ROWS=128, J3P=16, num_warps=4,
            )
            spec = torch.fft.irfftn(Yf, s=(G, G, G), dim=(-3, -2, -1), norm=self.spec_norm)
            _block_epilogue_kernel[(Hc // 16, B * S // T)](
                spec, x_in, self.skip_w[l], self.spec_bias[l], self.epi,
                S=S, C=Hc, CT=16, T=T, DO_GELU=do_gelu, num_warps=8)
            dst = self.xb if src is self.xa else self.xa
            _mlp_epilogue_kernel[grid](self.epi, x_in, self.mlp_w1[l], self.mlp_b1[l],
                                       self.mlp_w2[l], self.mlp_b2[l], self.sgw[l], dst,
                                       S=S, C=Hc, CH=self.mlp_w1[l].shape[0], T=T,
                                       DO_GELU=do_gelu, num_warps=8)
            src = dst
        TP = 16
        _proj_kernel[(B * S // TP,)](src, self.proj_w1, self.proj_b1, self.proj_w2, self.proj_b2,
                                     self.out_flat, S=S, C=Hc, CH=self.proj_w1.shape[0],
                                     COUT=self.proj_w2.shape[0], COUTP=16, T=TP, num_warps=8)

    def _run_fallback(self):
        B, G, S, Hc, n_layers = self.B, self.G, self.S, self.Hc, self.n_layers
        torch.bmm(self.bmm_w["lift1"], self.static_in.reshape(B, self.C + 3, S), out=self.lift_h)
        self.lift_h.add_(self.lift_b1[:, None])
        self.lift_h.copy_(F.gelu(self.lift_h))
        torch.bmm(self.bmm_w["lift2"], self.lift_h, out=self.lift_x)
        self.lift_x.add_(self.lift_b2[:, None])
        src = self.lift_x
        for l in range(n_layers):
            x_in = src
            do_gelu = l < n_layers - 1
            torch.bmm(self.bmm_w[(l, "sk")], x_in, out=self.skip_buf)
            x5 = x_in.view(B, Hc, G, G, G)
            Xf = torch.fft.rfftn(x5, dim=(-3, -2, -1), norm=self.spec_norm)
            self._torch_contract(Xf, self.Yf[l], l)
            spec = torch.fft.irfftn(self.Yf[l], s=(G, G, G), dim=(-3, -2, -1), norm=self.spec_norm)
            epi = self.epi
            torch.add(spec, self.spec_bias[l].reshape(1, Hc, 1, 1, 1), out=epi.view(B, Hc, G, G, G))
            epi.view(B, Hc, G, G, G).add_(self.skip_buf.view(B, Hc, G, G, G))
            if do_gelu:
                epi.copy_(F.gelu(epi))
            dst = self.xb if src is self.xa else self.xa
            torch.bmm(self.bmm_w[(l, "m1")], epi, out=self.m32)
            self.m32.add_(self.mlp_b1[l][:, None])
            self.m32.copy_(F.gelu(self.m32))
            torch.bmm(self.bmm_w[(l, "m2")], self.m32, out=self.m64)
            self.m64.add_(self.mlp_b2[l][:, None])
            self.m64.add_(x_in * self.sgw[l].reshape(1, Hc, 1))
            if do_gelu:
                self.m64.copy_(F.gelu(self.m64))
            dst.copy_(self.m64)
            src = dst
        torch.bmm(self.bmm_w["proj1"], src, out=self.proj_h)
        self.proj_h.add_(self.proj_b1[:, None])
        self.proj_h.copy_(F.gelu(self.proj_h))
        torch.bmm(self.bmm_w["proj2"], self.proj_h, out=self.out_flat)
        self.out_flat.add_(self.proj_b2[:, None])

    def _torch_contract(self, Xf, Yf, l):
        conv = self.model.fno_blocks.convs[l]
        w = conv.weight.to_tensor() if not torch.is_tensor(conv.weight) else conv.weight
        B, Hc = self.B, self.Hc
        J1, J2, K3 = self.J1, self.J2, self.K3
        N1, N2, S3 = self.N1, self.N2, self.S3
        Xflat = Xf.reshape(B, Hc, N1 * N2, S3)
        Gt = Xflat.index_select(2, self._rows)[..., :K3].reshape(B, Hc, J1, J2, K3)
        out = torch.einsum("bimnp,iomnp->bomnp", Gt, w)
        Yf[:, :, self._idx1.unsqueeze(1), self._idx2.unsqueeze(0), :K3] = out

    def _try_capture(self):
        try:
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._run_fast()
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
                self._run_fast()
            self.graph = g
            self.mode = "graph"
            return
        except Exception:
            self.graph = None
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        try:
            self._run_fast()
            self.mode = "eager"
        except Exception:
            self.use_triton = False
            self._run_fallback()
            self.mode = "torch"

    def cleanup(self):
        try:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        except Exception:
            pass
        self.graph = None
        for attr in ("static_in", "skip_buf", "epi", "m32", "m64", "lift_h", "lift_x",
                     "proj_h", "out_flat", "xa", "xb", "Yf", "wl",
                     "spec_bias", "skip_w", "mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2",
                     "sgw", "bmm_w", "_rows", "_idx1", "_idx2"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        if self._key is not None:
            _PLAN_CACHE.pop(self._key, None)
        self.ready = False

    def params_intact(self):
        for group in self.watch_ptrs:
            for p in group:
                if p.data_ptr() == 0:
                    return False
        return True

    def __call__(self, x, output_shape=None, **kwargs):
        if not x.is_contiguous():
            x = x.contiguous()
        self.static_in[:, :self.C].copy_(x)
        if self.graph is not None:
            self.graph.replay()
        else:
            if self.mode == "eager":
                self._run_fast()
            else:
                self._run_fallback()
        return self.out_flat.view(self.out_shape).clone()


_PLAN_CACHE = {}


def build(context):
    declaration = context.get("replacement_calls")
    specs = context["targets"]
    resources = context["resources"]
    if declaration is not None:
        idents = tuple(str(i) for i in declaration)
    else:
        idents = tuple(
            ident for ident, spec in specs.items()
            if spec.get("kind") == "module" and spec.get("target") == "fno"
        )
    if len(idents) != 1:
        raise ValueError(f"expected exactly one fno module site, got {idents!r}")
    ident = idents[0]
    model = context["modules"][ident]

    def forward(x, output_shape=None, **kwargs):
        key = (id(model), tuple(x.shape), str(x.device), str(x.dtype))
        plan = _PLAN_CACHE.get(key)
        if plan is None or not plan.ready or not plan.params_intact():
            if plan is not None:
                plan.cleanup()
            plan = _FnoPlan(model, x, resources)
            plan._key = key
            _PLAN_CACHE[key] = plan
        return plan(x, output_shape)

    return {ident: forward}
