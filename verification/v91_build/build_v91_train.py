"""build_v91_train.py -- apply the v9.1 changes to the pristine v9 train.py.
Re-runnable: reads v9_ref/train.py (sha checked), writes v91/train.py (CRLF)."""
import hashlib, sys
SRC, DST = "v9_ref/train.py", "v91/train.py"
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest() == "33cda2f9454efc343c53ab96c7030d3e28949ec9d4b8dfa4e46744423e0b795f", "not the v9 train.py"
t = raw.decode("utf-8").replace("\r\n", "\n")
n_edits = 0


def sub(old, new, count=1):
    global t, n_edits
    assert t.count(old) == count, f"expected {count} occurrence(s), found {t.count(old)}: {old[:90]!r}"
    t = t.replace(old, new)
    n_edits += 1


# ---- E1: header ------------------------------------------------------------
sub('''=============================================================================
v9 -- IDENTIFIABLE TOY TASK''',
'''=============================================================================
v9.1 -- ONE NEW ARM, NOTHING ELSE CHANGES. looped_clean_ws is looped_clean
plus the v8 causal prefix-cumulative slot workspace (the module dense_workspace
uses; --n-slots defaults to 8 for this arm), visited once per loop pass on the
shared core's output, inside the sandwich-normed 1/R branch. The loop is ONE
forward shared by both arms (LoopedClean.forward; LoopedCleanWS only fills two
hooks), the shared parameters are bit-identical under the same seed, and with
the workspace's broadcast gate forced to zero the logits are looped_clean's.
The task, the eval sets, the CSV columns and every v9 arm are untouched, so v9
and v9.1 rows are comparable and --report reads both (REPORT_HARNESS_VERSIONS).
run_plan_v9.md, "Phase W".

=============================================================================
v9 -- IDENTIFIABLE TOY TASK''')

# ---- E2: arm list ------------------------------------------------------------
sub('''                   copy-strata gate or it is reported as a failed run.
''',
'''                   copy-strata gate or it is reported as a failed run.
  looped_clean_ws  (v9.1) looped_clean + the causal slot-competition workspace
                   (dense_workspace's module, 8 slots unless --n-slots), visited
                   once per loop pass. The ONLY difference from looped_clean is
                   the workspace; same copy-strata gate. It costs parameters and
                   FLOPs, printed against looped_clean at start-up.
''')

# ---- E3: constants -----------------------------------------------------------
sub('''HARNESS_VERSION = "v9"
''', '''HARNESS_VERSION = "v9.1"
''')
sub('''CAUSAL_HARNESS_VERSIONS = ("v8", "v9")
''', '''CAUSAL_HARNESS_VERSIONS = ("v8", "v9", "v9.1")
# harness versions whose toy rows are comparable with this one's and are read
# together by --report: v9.1 adds an arm and changes no task, eval set, CSV
# column or existing arm
REPORT_HARNESS_VERSIONS = ("v9", "v9.1")
''')
sub('''        "looped_clean", "dense_perceiver", "dense_registers")
''', '''        "looped_clean", "dense_perceiver", "dense_registers",
        # v9.1
        "looped_clean_ws")
''')
sub('''LOOPED_ARMS = CARMA_ARMS + ("looped_clean",)
''', '''# the plain-CE, full-BPTT, sandwich-normed 1/R loop, without and with the workspace
CLEAN_LOOP_ARMS = ("looped_clean", "looped_clean_ws")
LOOPED_ARMS = CARMA_ARMS + CLEAN_LOOP_ARMS
# looped_clean_ws: slot count when --n-slots is not given (the preset default is 16)
LOOPED_WS_DEFAULT_SLOTS = 8
''')
sub('''BOTTLENECK_ARMS = {"dense_workspace": "competition", "dense_perceiver": "perceiver"}
''', '''BOTTLENECK_ARMS = {"dense_workspace": "competition", "dense_perceiver": "perceiver"}


def arm_n_slots(arm: str, args) -> Optional[int]:
    """Slot count an arm is BUILT and TAGGED with. --n-slots when given; for
    looped_clean_ws otherwise LOOPED_WS_DEFAULT_SLOTS, so its tag always
    carries _S<n>; None = the preset's count, untagged (every v9 arm)."""
    n = getattr(args, "n_slots", None)
    if arm == "looped_clean_ws":
        return int(n or LOOPED_WS_DEFAULT_SLOTS)
    return int(n) if n else None
''')

# ---- E4: LoopedClean.forward gets two no-op hooks; LoopedCleanWS -------------
sub('''    def _stack(self, stack, x, cos, sin, mask):
        for blk in stack:
            x, _, _ = blk(x, cos, sin, mask)
        return x

    def forward(self, input_ids: torch.Tensor, n_steps: Optional[int] = None, **_) -> dict:
        B, T = input_ids.shape
        R = int(n_steps or self.r_max)
''', '''    def _stack(self, stack, x, cos, sin, mask):
        for blk in stack:
            x, _, _ = blk(x, cos, sin, mask)
        return x

    # v9.1 hooks. No-ops here; LoopedCleanWS fills them. Both arms run the ONE
    # forward below, so the workspace is the only thing that can differ.
    def _loop_begin(self, batch: int, x: torch.Tensor):
        return None

    def _loop_visit(self, c: torch.Tensor, ws):
        return c, ws

    def _loop_report(self, ws) -> dict:
        return {}

    def forward(self, input_ids: torch.Tensor, n_steps: Optional[int] = None, **_) -> dict:
        B, T = input_ids.shape
        R = int(n_steps or self.r_max)
''')
sub('''        upd_rms = []
        for r in range(R):
            u = self.norm_pre(s) + self.loop_embed(torch.full((1,), r, device=s.device, dtype=torch.long))
            c = self._stack(self.core, u, cos, sin, mask)
            upd = self.norm_post(c - u) / R
''', '''        upd_rms = []
        ws = self._loop_begin(B, x)
        for r in range(R):
            u = self.norm_pre(s) + self.loop_embed(torch.full((1,), r, device=s.device, dtype=torch.long))
            c = self._stack(self.core, u, cos, sin, mask)
            c, ws = self._loop_visit(c, ws)
            upd = self.norm_post(c - u) / R
''')
sub('''        h = self.final_norm(self._stack(self.coda, s, cos, sin, mask))
        return {"logits": self.lm_head(h), "hidden": h, "moe_stats": [], "causal": None,
                "p_halt": None, "n_steps_executed": R, "loop_state_rms": state_rms,
                "loop_update_rms": upd_rms, "loop_cos_final": cos_final}

    def loss(self, out: dict, targets: torch.Tensor, lm_override=None, **_) -> dict:
        if lm_override is not None:
            lm = lm_override[0]
        else:
            lg = out["logits"]
            lm = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), targets[:, 1:].reshape(-1))
        return {"lm": lm, "total": lm}
''', '''        h = self.final_norm(self._stack(self.coda, s, cos, sin, mask))
        out = {"logits": self.lm_head(h), "hidden": h, "moe_stats": [], "causal": None,
               "p_halt": None, "n_steps_executed": R, "loop_state_rms": state_rms,
               "loop_update_rms": upd_rms, "loop_cos_final": cos_final}
        out.update(self._loop_report(ws))
        return out

    def loss(self, out: dict, targets: torch.Tensor, lm_override=None, **_) -> dict:
        if lm_override is not None:
            lm = lm_override[0]
        else:
            lg = out["logits"]
            lm = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), targets[:, 1:].reshape(-1))
        return {"lm": lm, "total": lm}


class LoopedCleanWS(LoopedClean):
    """looped_clean_ws arm (v9.1): looped_clean plus the causal slot workspace.

        embed -> prelude -> R x [ u = N_pre(s) + loop_embed(r)
                                  c = Core(u)
                                  c, slots = Workspace(c, slots)        <- the one addition
                                  s <- s + (1/R) * N_post(c - u) ] -> coda -> lm_head

    Exactly one variable differs from looped_clean: the workspace.

    * The loop is LoopedClean.forward itself (this class only fills its two
      hooks): same prelude / shared core / coda, same loop count, same
      sandwich norm, same 1/R branch scale, same loop-index embedding, plain
      cross-entropy (the inherited `loss`), full backprop through all R passes
      -- including through the slot state, which is carried from pass to pass
      and never detached. No MoE, no PonderNet, no halting, no auxiliary loss.
    * The workspace is dense_workspace's module, called the way DenseBaseline
      calls it: GlobalWorkspace(decoder=True) in causal mode, write_mode
      "competition" (softmax over slots per token, prefix-cumulative write so
      the slots read at position t are a function of tokens <= t), queries
      from the position-independent initial slots on every visit, --ws-mlp
      honoured. It is visited once per loop pass, where dense_workspace visits
      it once per n_core_layers blocks: on the output of the core stack.
    * Placement. The visit sits INSIDE the loop branch, before N_post. The
      broadcast therefore reaches the state only through the same N_post and
      1/R that bound the core's own update, and the two properties that define
      looped_clean (R passes add O(1) to the stream; every per-pass update is
      RMS-normalised) still hold. Applying the workspace to the state after
      the update (CarmaModel's placement) would add a second, un-normalised,
      un-scaled residual path R times -- a second variable.
    * Init. LoopedClean.__init__ runs first and consumes the global RNG
      exactly as in looped_clean; the workspace is then built and initialised
      from a PRIVATE generator and the global RNG state is restored. Under the
      same seed every parameter the two arms share is bit-identical and so is
      everything drawn from the global RNG afterwards. The workspace follows
      DenseBaseline's rule: fan-in std, out_proj x 1/sqrt(2 n_res) and zero
      under --out-init zero (so at init, under the default, this arm computes
      looped_clean's function exactly; the core is still exempt from zero
      init, and the branch c - u is never zero).
    * `close_workspace_gate_()` forces the broadcast gate to exactly 0. The
      gate is the workspace's only path into the token stream, so the logits
      are then looped_clean's (tests N3/N4).

    COST. The workspace adds parameters and, with the default per-(position,
    slot) write MLP, 8*T*S*D^2 FLOPs per visit: this arm is not budget-matched
    to looped_clean. run_one prints both arms' parameters and measured FLOPs.

    Extra diagnostics (no grad): `ws_bcast_rms` (RMS of the broadcast added to
    the core output at each visit; 0 = the workspace is not being used),
    `ws_gate_mean` (mean sigmoid of the broadcast gate) and `workspace` (slot
    competition statistics of the last visit).
    """

    def __init__(self, bb: BackboneConfig, r_max: int, loop_embed_kind: str = "learned",
                 workspace_cfg=None):
        if workspace_cfg is None:
            raise ValueError("LoopedCleanWS needs a WorkspaceConfig")
        if not getattr(workspace_cfg, "causal", False):
            raise ValueError("looped_clean_ws exists only with the causal workspace (workspace.causal=True); "
                             "it has no pre-v8 form")
        super().__init__(bb, r_max, loop_embed_kind)          # RNG use identical to looped_clean
        st = torch.get_rng_state()
        self.workspace = GlobalWorkspace(bb.d_model, workspace_cfg, bb.norm_eps, decoder=True)
        self._init_workspace(st)
        torch.set_rng_state(st)                               # the global stream never saw the workspace

    def _init_workspace(self, rng_state_before: torch.Tensor) -> None:
        bb, ws = self.cfg, self.workspace
        fork = torch.Generator(device="cpu")
        fork.set_state(rng_state_before)
        g = torch.Generator(device="cpu").manual_seed(int(torch.randint(0, 2 ** 62, (1,), generator=fork)))
        zero_out = getattr(bb, "init_out", "scaled") == "zero"
        with torch.no_grad():
            ws.slot_init_mu.copy_(torch.randn(ws.slot_init_mu.shape, generator=g) * 0.02)
            for m in ws.modules():
                if not isinstance(m, nn.Linear):
                    continue
                std = 0.02 if bb.init_scheme == "flat_0.02" else m.in_features ** -0.5
                if m is ws.out_proj:                          # the residual output projection
                    std *= self.res_scale
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * std)
                if zero_out and m is ws.out_proj:
                    m.weight.zero_()
                if m.bias is not None:
                    m.bias.zero_()

    def close_workspace_gate_(self) -> "LoopedCleanWS":
        """Force the workspace's write into the token stream to exactly zero:
        sigmoid(-inf) == 0.0, and the gate multiplies the whole broadcast."""
        with torch.no_grad():
            self.workspace.bcast_gate.fill_(float("-inf"))
        self.workspace.bcast_gate.requires_grad_(False)
        return self

    def _loop_begin(self, batch: int, x: torch.Tensor):
        slots0 = self.workspace.init_slots(batch, x.device, x.dtype)
        return {"slots0": slots0, "slots": slots0, "attn": None, "bcast_rms": []}

    def _loop_visit(self, c: torch.Tensor, ws):
        # the call DenseBaseline makes; per-position slot state (B, T, S, D)
        # carried across passes, NOT detached (full BPTT)
        c2, ws["slots"], ws["attn"] = self.workspace(c, ws["slots"], query_slots=ws["slots0"])
        ws["bcast_rms"].append(float((c2 - c).detach().float().pow(2).mean().sqrt()))
        return c2, ws

    def _loop_report(self, ws) -> dict:
        return {"ws_bcast_rms": ws["bcast_rms"],
                "ws_gate_mean": float(torch.sigmoid(self.workspace.bcast_gate.detach().float()).mean()),
                "workspace": GlobalWorkspace.competition_stats(ws["attn"])}
''')

# ---- E5: residual init --------------------------------------------------------
sub('''        if arm == "looped_clean":                 # LoopedClean has no built-in default
''', '''        if arm in CLEAN_LOOP_ARMS:                # LoopedClean has no built-in default
''')

# ---- E6: build_model ------------------------------------------------------------
sub('''    elif arm == "looped_clean":
        bb_c = BackboneConfig(**{**asdict(cfg.backbone), "d_head": None, "use_moe": False,
                                 "init_n_res": residual_n_res(arm, cfg, args)})
        model = LoopedClean(bb_c, args.r, args.loop_embed)
        meta.update({"weight_tied": True, "workspace": False, "moe": False, "pondernet": False,
                     "aux_losses": False, "bptt": "full", "loop_branch_scale": "1/R",
                     "sandwich_norm": True})
''', '''    elif arm in CLEAN_LOOP_ARMS:
        bb_c = BackboneConfig(**{**asdict(cfg.backbone), "d_head": None, "use_moe": False,
                                 "init_n_res": residual_n_res(arm, cfg, args)})
        with_ws = arm == "looped_clean_ws"
        if with_ws:
            if legacy:
                raise ValueError("looped_clean_ws (v9.1) has no pre-v8 form: it is only built with the "
                                 "causal workspace")
            ws_cfg = copy.deepcopy(cfg.workspace)             # dense_workspace's module and settings
            ws_cfg.n_slots = arm_n_slots(arm, args)
            ws_cfg.write_mode = "competition"
            model = LoopedCleanWS(bb_c, args.r, args.loop_embed, ws_cfg)
        else:
            model = LoopedClean(bb_c, args.r, args.loop_embed)
        meta.update({"weight_tied": True, "workspace": with_ws, "moe": False, "pondernet": False,
                     "aux_losses": False, "bptt": "full", "loop_branch_scale": "1/R",
                     "sandwich_norm": True})
        if with_ws:
            meta["n_slots"] = ws_cfg.n_slots
            meta["write_mode"] = ws_cfg.write_mode
            meta["workspace_causal"] = bool(ws_cfg.causal)
            meta["ws_mlp"] = ws_cfg.causal_mlp
            meta["workspace_visits"] = "once per loop pass, on the core output, inside the 1/R sandwich-normed branch"
            meta["workspace_params"] = sum(p.numel() for p in model.workspace.parameters())
''')

# ---- E7: run tag ----------------------------------------------------------------
sub('''    if getattr(args, "n_slots", None):
        tag += f"_S{args.n_slots}"
''', '''    if arm_n_slots(arm, args):                    # v9.1: looped_clean_ws always carries its slot count
        tag += f"_S{arm_n_slots(arm, args)}"
''')

# ---- E8: resume check on the EFFECTIVE slot count -------------------------------
sub('''                if k in saved and saved[k] != getattr(args, k, saved[k]):
                    raise SystemExit(f"[resume] {tag}: checkpoint {ckpt.path()} was written with "
''', '''                if k == "n_slots" and arm == "looped_clean_ws" and \\
                        (saved.get(k) or LOOPED_WS_DEFAULT_SLOTS) == arm_n_slots(arm, args):
                    continue                      # default 8 and an explicit --n-slots 8 are one run
                if k in saved and saved[k] != getattr(args, k, saved[k]):
                    raise SystemExit(f"[resume] {tag}: checkpoint {ckpt.path()} was written with "
''')

# ---- E9: budget against looped_clean, same instrument, same input ---------------
sub('''        meta["chain_tokens_per_example"] = (round(float((2 * pb["chain_len"] + 1).float().mean()), 2)
                                            if world.cot else 0)
''', '''        meta["chain_tokens_per_example"] = (round(float((2 * pb["chain_len"] + 1).float().mean()), 2)
                                            if world.cot else 0)
        if arm == "looped_clean_ws":
            # v9.1: this arm is read against looped_clean, so that arm's budget
            # is measured here too (CPU twin, RNG state restored afterwards)
            st_rng = rng_state()
            twin, twin_meta = build_model("looped_clean", cfg, args, torch.device("cpu"))
            px = probe_x.cpu()
            meta["looped_clean_params"] = twin_meta["params"]
            meta["looped_clean_flops_per_example"] = measure_flops_per_example(
                twin, px, **fwd_kwargs("looped_clean", world, px, cfg, args))
            del twin
            load_rng_state(st_rng)
''')
sub('''    arm_def = {k: v for k, v in meta.items() if k not in ("params", "trainable", "flops_per_example")}
''', '''    if "looped_clean_flops_per_example" in meta:
        p1, p0 = meta["params"], meta["looped_clean_params"]
        f1, f0 = meta["flops_per_example"] / 1e9, meta["looped_clean_flops_per_example"] / 1e9
        print(f"       vs looped_clean: params {p1:,} vs {p0:,} (+{p1 - p0:,}, x{p1 / p0:.3f}) | "
              f"GFLOP/ex {f1:.3f} vs {f0:.3f} (+{f1 - f0:.3f}, x{f1 / f0:.3f}) | "
              f"{meta['n_slots']} slots, {args.r} visits. The workspace is not budget-free: read any "
              f"gain over looped_clean against this extra cost.", flush=True)
    arm_def = {k: v for k, v in meta.items() if k not in ("params", "trainable", "flops_per_example")}
''')

# ---- E10: step line ---------------------------------------------------------------
sub('''                  + (f"  cos {row['loop_cos_final']}" if "loop_cos_final" in row else "")
                  + f"  {row['tokens_per_s']:.0f} tok/s", flush=True)
''', '''                  + (f"  cos {row['loop_cos_final']}" if "loop_cos_final" in row else "")
                  + (f"  ws-bcast {max(out['ws_bcast_rms']):.4f} gate {out['ws_gate_mean']:.3f}"
                     if out.get("ws_bcast_rms") else "")
                  + f"  {row['tokens_per_s']:.0f} tok/s", flush=True)
''')

# ---- E11: copy gate wording ---------------------------------------------------------
sub('''                looped_clean arm: a loop that cannot learn to copy is a FAILED
                RUN, reported as such, never as 'recurrence is not sufficient'.''',
'''                looped_clean and looped_clean_ws arms: a loop that cannot learn
                to copy is a FAILED RUN, reported as such, never as 'recurrence
                is not sufficient' (or 'the workspace hurts').''')
sub('''                  + ("REPORT AS A FAILED RUN" if arm == "looped_clean" else "flagged"), flush=True)
''', '''                  + ("REPORT AS A FAILED RUN" if arm in CLEAN_LOOP_ARMS else "flagged"), flush=True)
''')

# ---- E12: parser help -----------------------------------------------------------------
sub('''                        "looped_clean runs that fail it are reported as FAILED runs")
''', '''                        "looped_clean / looped_clean_ws runs that fail it are reported as FAILED runs")
''')
sub('''                   help="workspace slot count override (slot-count sweep {1,2,4,8,16}); tagged _S<n>")
''', '''                   help="workspace slot count override (slot-count sweep {1,2,4,8,16}); tagged _S<n>. "
                        "looped_clean_ws uses 8 when this is not given (and is always tagged _S<n>)")
''')

# ---- E13: --report reads v9 and v9.1 rows together --------------------------------------
sub('''                if r.get("harness") != HARNESS_VERSION:
                    continue
                run = (f.stem[len("eval_"):],)
''', '''                if r.get("harness") not in REPORT_HARNESS_VERSIONS:
                    continue
                run = (f.stem[len("eval_"):],)
''')
sub('''    lines = [f"# Results ({task}, harness {HARNESS_VERSION})", "",
''', '''    lines = [f"# Results ({task}, harness {HARNESS_VERSION}; rows written by {' / '.join(REPORT_HARNESS_VERSIONS)})", "",
''')
sub('''                if r.get("harness") not in (HARNESS_VERSION, None):
                    continue
''', '''                if r.get("harness") not in (*REPORT_HARNESS_VERSIONS, None):
                    continue
''')

out = t.replace("\n", "\r\n").encode("utf-8")
open(DST, "wb").write(out)
print(f"{n_edits} edits applied; {DST}: {len(out)} bytes, {t.count(chr(10))} lines, sha256 {hashlib.sha256(out).hexdigest()}")
