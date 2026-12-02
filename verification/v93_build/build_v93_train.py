# Patch v9.2.1 train.py -> v9.3 (design D2 of research_v10.md). Exact-string
# substitutions with count checks.
import sys, hashlib
SRC, DST = sys.argv[1], sys.argv[2]
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("687d887dbf526127"), "not the v9.2.1 train.py"
t = raw.decode("utf-8").replace("\r\n", "\n")


def sub(old, new, count=1):
    global t
    n = t.count(old)
    assert n == count, (n, old[:120])
    t = t.replace(old, new)


# ---- 1. module docstring ---------------------------------------------------------------
sub('''=============================================================================
v9.2.1 -- --rescore CONTROLS ONLY.''', '''=============================================================================
v9.3 -- DESIGN D2 OF research_v10.md: TWO KEY-ADDRESSED MEMORY ARMS. Every
existing arm, the task, the eval sets and the CSV columns are unchanged.
  * looped_clean_sum and looped_clean_mean are looped_clean plus ONE module,
    KeyMemory, visited once per loop pass where looped_clean_ws visits its
    workspace: on the core output, inside the loop branch, before N_post and
    the 1/R scale. With h = the core output at each position:
        beta_j = sigmoid(w_beta . h_j)          k_j = W_k h_j / ||W_k h_j||
        v_j    = W_v h_j                        q_t = W_q h_t / ||W_q h_t||
        F_t    = sum_{j<=t} beta_j v_j k_j^T    (d_k = 32, d_v = 64)
        o_t    = F_t q_t                        (sum: NO normalisation)
        h_t   <- h_t + gamma * W_o o_t          (gamma a learned scalar, init 1)
    looped_clean_mean differs in one line: o_t = F_t q_t / (eps + sum_{j<=t}
    beta_j |k_j . q_t|), eps = 1e-6. The memory is recomputed from the current
    states on every pass (no state carried between passes). Computed as
    S[t, j] = beta_j (k_j . q_t) for j <= t (exact zeros above the diagonal)
    and o = S v, which equals F_t q_t without materialising F.
  * Init: LoopedClean's parameters and the global RNG stream are those of
    looped_clean (the memory is drawn from a private generator); W_o is zero
    under --out-init zero, so both arms start as looped_clean's function.
    close_memory_() sets gamma = 0: the logits are then looped_clean's.
  * Budget: about +0.4% parameters and about +0.7% FLOPs at the small preset
    (measured and printed against looped_clean at start-up), so looped_clean
    at the same R is the fair control.
  * --rescore: cells_<tag>.csv gains longest-path strata (column L_stratum;
    rows L=0..L>=5 x delta), and the log and rescore_<tag>.json carry the
    headline cells P>=3 and L>=5 (delta != 0 and all) with Wilson intervals.
  * --args-from CKPT: take every run setting from a checkpoint's saved
    arguments except --arms, --seeds, --ckpt-dir, --log-dir and --device;
    options given explicitly on the command line win. For running a new arm
    with the exact flags of an existing run.

=============================================================================
v9.2.1 -- --rescore CONTROLS ONLY.''')

sub('''  looped_clean_ws  (v9.1) looped_clean + the causal slot-competition workspace
''', '''  looped_clean_sum / looped_clean_mean (v9.3) looped_clean + a key-addressed
                   memory visited once per pass (sum read / normalised read);
                   one module differs from looped_clean, one line between them.
  looped_clean_ws  (v9.1) looped_clean + the causal slot-competition workspace
''')

# ---- 2. versions and arm registries ---------------------------------------------------
sub('HARNESS_VERSION = "v9.2.1"\n', 'HARNESS_VERSION = "v9.3"\n')
sub('CAUSAL_HARNESS_VERSIONS = ("v8", "v9", "v9.1", "v9.2", "v9.2.1")',
    'CAUSAL_HARNESS_VERSIONS = ("v8", "v9", "v9.1", "v9.2", "v9.2.1", "v9.3")')
sub('REPORT_HARNESS_VERSIONS = ("v9", "v9.1", "v9.2", "v9.2.1")',
    'REPORT_HARNESS_VERSIONS = ("v9", "v9.1", "v9.2", "v9.2.1", "v9.3")')
sub('''        # v9.1
        "looped_clean_ws")''', '''        # v9.1
        "looped_clean_ws",
        # v9.3
        "looped_clean_sum", "looped_clean_mean")''')
sub('''CLEAN_LOOP_ARMS = ("looped_clean", "looped_clean_ws")''',
    '''CLEAN_LOOP_ARMS = ("looped_clean", "looped_clean_ws", "looped_clean_sum", "looped_clean_mean")
# v9.3: the key-addressed memory arms -> does the read normalise? (the one line)
MEMORY_ARMS = {"looped_clean_sum": False, "looped_clean_mean": True}
MEM_DK, MEM_DV, MEM_EPS = 32, 64, 1e-6''')

# ---- 3. the module and the arm class ----------------------------------------------------
sub('''def fwd_kwargs(arm: str, world, ids: torch.Tensor, cfg, args, interv=None,
''', '''class KeyMemory(nn.Module):
    """v9.3, design D2 of research_v10.md: a causal key-addressed memory with a
    SUM-PRESERVING read (normalise=False, looped_clean_sum) or the normalised
    read of the same module (normalise=True, looped_clean_mean).

        beta_j = sigmoid(w_beta . h_j)          k_j = W_k h_j / ||W_k h_j||
        v_j    = W_v h_j                        q_t = W_q h_t / ||W_q h_t||
        F_t    = sum_{j<=t} beta_j v_j k_j^T
        o_t    = F_t q_t   [ / (eps + sum_{j<=t} beta_j |k_j . q_t|)  if normalise ]
        out_t  = h_t + gamma * W_o o_t

    F_t q_t = sum_{j<=t} beta_j (k_j . q_t) v_j, so the read is computed as
    S @ v with S[t, j] = beta_j (k_j . q_t) for j <= t and exactly 0 for
    j > t (masked_fill), so position t reads only positions <= t. This is the
    cumulative outer-product recurrence
    without the (T, d_v, d_k) state. A sum read grows with the number of
    matching writes (count-sensitive); the normalised read is their weighted
    mean (count-blind, Xu et al. 1810.00826). Everything else is shared.

    No input normalisation is applied: h is the core's output as the formula
    states (keys and queries are unit vectors whatever |h| is; v and beta are
    not). forward returns (out, o)."""

    def __init__(self, d_model: int, d_k: int = MEM_DK, d_v: int = MEM_DV, normalise: bool = False,
                 eps: float = MEM_EPS):
        super().__init__()
        self.w_beta = nn.Linear(d_model, 1)
        self.w_k = nn.Linear(d_model, d_k, bias=False)
        self.w_q = nn.Linear(d_model, d_k, bias=False)
        self.w_v = nn.Linear(d_model, d_v, bias=False)
        self.w_o = nn.Linear(d_v, d_model, bias=False)
        self.gamma = nn.Parameter(torch.ones(()))
        self.normalise, self.eps, self.d_k, self.d_v = bool(normalise), float(eps), d_k, d_v

    def forward(self, h: torch.Tensor):
        T = h.shape[1]
        beta = torch.sigmoid(self.w_beta(h)).transpose(1, 2)              # (B, 1, T): beta_j
        k = F.normalize(self.w_k(h), dim=-1)
        q = F.normalize(self.w_q(h), dim=-1)
        v = self.w_v(h)
        later = torch.ones(T, T, dtype=torch.bool, device=h.device).triu(1)   # j > t
        S = ((q @ k.transpose(1, 2)) * beta).masked_fill(later, 0.0)      # S[t, j] = beta_j (k_j . q_t)
        o = S @ v                                                         # o_t = F_t q_t
        o = o / (self.eps + S.abs().sum(-1, keepdim=True)) if self.normalise else o   # the one line
        return h + self.gamma * self.w_o(o), o


class LoopedCleanMem(LoopedClean):
    """looped_clean_sum / looped_clean_mean arms (v9.3): looped_clean plus one
    KeyMemory, visited once per loop pass.

        embed -> prelude -> R x [ u = N_pre(s) + loop_embed(r)
                                  c = Core(u)
                                  c = KeyMemory(c)                      <- the one addition
                                  s <- s + (1/R) * N_post(c - u) ] -> coda -> lm_head

    * The loop is LoopedClean.forward (this class fills its hooks), as for
      looped_clean_ws, and the memory sits where the workspace sits: on the
      core's output, inside the branch, before N_post and 1/R.
      NOTE: N_post is a per-token RMS norm of the whole branch c - u. A common
      rescaling of the branch is normalised away, so a count carried by the
      MAGNITUDE of the memory read survives only relative to the rest of the
      branch (the direction of c - u + gamma W_o o changes with |o| as long
      as c - u is not negligible). This is the placement the D2 brief asked
      for; it is a property to keep in mind when reading a null result.
    * Recomputed from the current states every pass: nothing is carried
      between passes, so --eval-loops r and the per-pass readout need nothing
      new.
    * Init: LoopedClean.__init__ runs first and uses the global RNG exactly as
      looped_clean; the memory is initialised from a private generator and
      the global state restored, so shared parameters are bit-identical under
      the same seed. w_beta, W_k, W_q, W_v: fan-in std (0.02 under
      flat_0.02); W_o: fan-in x 1/sqrt(2 n_res), zero under --out-init zero;
      biases 0; gamma = 1. The sum and mean arms draw identical memory
      weights (the normalise flag uses no randomness).
    * close_memory_() sets gamma = 0 exactly: the arm then computes
      looped_clean's logits.
    Extra diagnostics (no grad): mem_write_rms (RMS of gamma W_o o per visit)
    and mem_read_rms (RMS of o per visit), mem_gamma."""

    def __init__(self, bb: BackboneConfig, r_max: int, loop_embed_kind: str = "learned",
                 normalise: bool = False):
        super().__init__(bb, r_max, loop_embed_kind)          # RNG use identical to looped_clean
        st = torch.get_rng_state()
        self.memory = KeyMemory(bb.d_model, MEM_DK, MEM_DV, normalise=normalise)
        self._init_memory(st)
        torch.set_rng_state(st)                               # the global stream never saw the memory

    def _init_memory(self, rng_state_before: torch.Tensor) -> None:
        bb, mem = self.cfg, self.memory
        fork = torch.Generator(device="cpu")
        fork.set_state(rng_state_before)
        g = torch.Generator(device="cpu").manual_seed(int(torch.randint(0, 2 ** 62, (1,), generator=fork)))
        zero_out = getattr(bb, "init_out", "scaled") == "zero"
        with torch.no_grad():
            for m in (mem.w_beta, mem.w_k, mem.w_q, mem.w_v, mem.w_o):
                std = 0.02 if bb.init_scheme == "flat_0.02" else m.in_features ** -0.5
                if m is mem.w_o:
                    std *= self.res_scale
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * std)
                if zero_out and m is mem.w_o:
                    m.weight.zero_()
                if m.bias is not None:
                    m.bias.zero_()
            mem.gamma.fill_(1.0)

    def close_memory_(self) -> "LoopedCleanMem":
        """gamma = 0 exactly (and frozen): the memory adds 0 * W_o o = 0."""
        with torch.no_grad():
            self.memory.gamma.zero_()
        self.memory.gamma.requires_grad_(False)
        return self

    def _loop_begin(self, batch: int, x: torch.Tensor):
        return {"write_rms": [], "read_rms": []}

    def _loop_visit(self, c: torch.Tensor, st):
        c2, o = self.memory(c)
        st["write_rms"].append(float((c2 - c).detach().float().pow(2).mean().sqrt()))
        st["read_rms"].append(float(o.detach().float().pow(2).mean().sqrt()))
        return c2, st

    def _loop_report(self, st) -> dict:
        return {"mem_write_rms": st["write_rms"], "mem_read_rms": st["read_rms"],
                "mem_gamma": float(self.memory.gamma.detach().float())}


def fwd_kwargs(arm: str, world, ids: torch.Tensor, cfg, args, interv=None,
''')

# ---- 4. build_model ---------------------------------------------------------------------
sub('''            model = LoopedCleanWS(bb_c, args.r, args.loop_embed, ws_cfg)
        else:
            model = LoopedClean(bb_c, args.r, args.loop_embed)
''', '''            model = LoopedCleanWS(bb_c, args.r, args.loop_embed, ws_cfg)
        elif arm in MEMORY_ARMS:
            if legacy:
                raise ValueError(f"{arm} (v9.3) has no pre-v8 form")
            model = LoopedCleanMem(bb_c, args.r, args.loop_embed, normalise=MEMORY_ARMS[arm])
        else:
            model = LoopedClean(bb_c, args.r, args.loop_embed)
''')
sub('''            meta["workspace_params"] = sum(p.numel() for p in model.workspace.parameters())
    else:
        c = copy.deepcopy(cfg)
''', '''            meta["workspace_params"] = sum(p.numel() for p in model.workspace.parameters())
        if arm in MEMORY_ARMS:
            meta.update({"memory": "key_addressed", "memory_read": "mean" if MEMORY_ARMS[arm] else "sum",
                         "mem_d_k": MEM_DK, "mem_d_v": MEM_DV, "mem_eps": MEM_EPS,
                         "memory_visits": "once per loop pass, on the core output, inside the 1/R sandwich-normed "
                                          "branch; recomputed each pass (no carry)",
                         "memory_params": sum(p.numel() for p in model.memory.parameters())})
    else:
        c = copy.deepcopy(cfg)
''')

# ---- 5. run_one: budget against looped_clean --------------------------------------------
sub('''        if arm == "looped_clean_ws":
            # v9.1: this arm is read against looped_clean, so that arm's budget''',
    '''        if arm == "looped_clean_ws" or arm in MEMORY_ARMS:
            # v9.1 / v9.3: this arm is read against looped_clean, so that arm's budget''')
sub('''              f"{meta['n_slots']} slots, {args.r} visits. The workspace is not budget-free: read any "
              f"gain over looped_clean against this extra cost.", flush=True)''',
    '''              + (f"{meta['n_slots']} slots, {args.r} visits. The workspace is not budget-free: read any "
                 f"gain over looped_clean against this extra cost." if "n_slots" in meta else
                 f"key memory, {meta.get('memory_read')} read, d_k {meta.get('mem_d_k')} d_v "
                 f"{meta.get('mem_d_v')}, {args.r} visits: looped_clean at the same R is the control."),
              flush=True)''')

# ---- 6. training log line ------------------------------------------------------------------
sub('''                  + (f"  ws-bcast {max(out['ws_bcast_rms']):.4f} gate {out['ws_gate_mean']:.3f}"
                     if out.get("ws_bcast_rms") else "")
''', '''                  + (f"  ws-bcast {max(out['ws_bcast_rms']):.4f} gate {out['ws_gate_mean']:.3f}"
                     if out.get("ws_bcast_rms") else "")
                  + (f"  mem-write {max(out['mem_write_rms']):.4f} read {max(out['mem_read_rms']):.3f} "
                     f"gamma {out['mem_gamma']:.3f}" if out.get("mem_write_rms") else "")
''')

# ---- 7. help texts ---------------------------------------------------------------------------
sub('''"looped_clean / looped_clean_ws runs that fail it are reported as FAILED runs")''',
    '''"looped_clean / looped_clean_ws / looped_clean_sum / looped_clean_mean runs that fail it "
                        "are reported as FAILED runs")''')

# ---- 8. cells: longest-path strata and headline cells -------------------------------------
sub('''                rows.append({**base, "hop_stratum": hn, "P_stratum": pn, "delta": dn, "n": n, "acc": k / n,
''', '''                rows.append({**base, "hop_stratum": hn, "P_stratum": pn, "L_stratum": "all", "delta": dn,
                             "n": n, "acc": k / n,
''')
sub('''                             "mean_L": float(es.path["L"][m].float().mean()),
                             "mean_P": float(es.path["P"][m].float().mean())})
    return rows
''', '''                             "mean_L": float(es.path["L"][m].float().mean()),
                             "mean_P": float(es.path["P"][m].float().mean())})
    # v9.3: longest-path strata (all hops, all P) x delta
    Lp = es.path["L"]
    for li, ln in enumerate(L_STRATA):
        lm = (Lp == li) if li < len(L_STRATA) - 1 else (Lp >= li)
        for dz, dn in ((None, "all"), (True, "delta=0"), (False, "delta!=0")):
            m = lm if dz is None else lm & (d0 == dz)
            n = int(m.sum())
            if n == 0:
                continue
            ok = pred[m] == ans[m]
            k, nw = int(ok.sum()), int((~ok).sum())
            lo, hi_ = wilson_interval(k, n)
            rows.append({**base, "hop_stratum": "all", "P_stratum": "all", "L_stratum": ln, "delta": dn,
                         "n": n, "acc": k / n, "wilson_lo": lo, "wilson_hi": hi_,
                         "single_shift_acc": float((single[m] == ans[m]).float().mean()),
                         "copy_acc": float((copy[m] == ans[m]).float().mean()),
                         "n_wrong": nw,
                         "wrong_eq_single_shift": float((pred[m][~ok] == single[m][~ok]).float().mean()) if nw else "",
                         "wrong_eq_copy": float((pred[m][~ok] == copy[m][~ok]).float().mean()) if nw else "",
                         "mean_L": float(Lp[m].float().mean()), "mean_P": float(es.path["P"][m].float().mean())})
    return rows


HEADLINE_CELLS = (("P>=3", "delta!=0"), ("L>=5", "delta!=0"), ("P>=3", "all"), ("L>=5", "all"))


def _headline_cells(cells: List[dict]) -> dict:
    """The cells of run_plan_v9.md phase D2: P>=3 and L>=5 (all hops), delta != 0
    and all, with Wilson intervals."""
    out = {}
    for which, dn in HEADLINE_CELLS:
        key = "P_stratum" if which.startswith("P") else "L_stratum"
        other = "L_stratum" if key == "P_stratum" else "P_stratum"
        r = next((c for c in cells if c[key] == which and c[other] == "all" and c["hop_stratum"] == "all"
                  and c["delta"] == dn), None)
        if r is not None:
            out[f"{which},{dn}"] = {"n": r["n"], "correct": round(r["acc"] * r["n"]), "acc": r["acc"],
                                    "wilson_lo": r["wilson_lo"], "wilson_hi": r["wilson_hi"],
                                    "single_shift_acc": r["single_shift_acc"], "copy_acc": r["copy_acc"]}
    return out
''')

sub('''        pred = collect[(label, n, main_loops)]
        cell_rows += _cell_rows(base, es, pred)
''', '''        pred = collect[(label, n, main_loops)]
        cr = _cell_rows(base, es, pred)
        cell_rows += cr
        hl = _headline_cells(cr)
        headline[f"{label}_N{n}"] = hl
        print(f"  [cells] {label} N={n}: " + " | ".join(
            f"{k} {v['correct']}/{v['n']} = {v['acc']:.3f} [{v['wilson_lo']:.3f}, {v['wilson_hi']:.3f}] "
            f"(single shift {v['single_shift_acc']:.3f})" for k, v in hl.items() if k.endswith("delta!=0")),
            flush=True)
''')
sub('''    ex_rows, cell_rows, pass_rows, checks = [], [], [], {}
''', '''    ex_rows, cell_rows, pass_rows, checks, headline = [], [], [], {}, {}
''')
sub('''               "control_failures": failures, "controls_passed": not failures,
''', '''               "control_failures": failures, "controls_passed": not failures,
               "headline_cells": headline,
''')

# ---- 9. --args-from ------------------------------------------------------------------------------
sub('''    g = p.add_argument_group("v9.2: per-example rescoring of existing checkpoints (evaluation only)")
''', '''    g = p.add_argument_group("v9.3: run settings from an existing checkpoint")
    g.add_argument("--args-from", default=None, metavar="CKPT",
                   help="take every run setting from this checkpoint's saved arguments, except --arms, "
                        "--seeds, --ckpt-dir, --log-dir and --device; any option given explicitly on this "
                        "command line wins. Prints what was taken. For a new arm with an existing run's flags")

    g = p.add_argument_group("v9.2: per-example rescoring of existing checkpoints (evaluation only)")
''')
sub('''def explicit_cli(argv=None) -> dict:
''', '''ARGS_FROM_SKIP = ("arms", "seeds", "ckpt_dir", "log_dir", "device", "args_from", "harness_version", "smoke",
                  "rescore", "rescore_out", "rescore_run_log", "report", "audit", "audit_out")


def apply_args_from(args, cli: dict, path: str) -> dict:
    """--args-from: set every option the checkpoint saved (its run's argument
    namespace, after the harness resolved defaults such as --r) on `args`,
    except ARGS_FROM_SKIP and options explicitly given (`cli`)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    saved = dict(state.get("args") or {})
    del state
    if not saved:
        raise SystemExit(f"[args-from] {path}: no saved arguments in this checkpoint")
    dests = {a.dest for a in build_parser()._actions}
    taken, explicit, unknown = {}, {}, []
    for k, v in saved.items():
        if k.startswith("_") or k in ARGS_FROM_SKIP:
            continue
        if k not in dests:
            unknown.append(k)
            continue
        if k in cli:
            explicit[k] = cli[k]
            continue
        setattr(args, k, v)
        taken[k] = v
    rec = {"checkpoint": str(path), "written_by_harness": saved.get("harness_version"), "taken": taken,
           "explicit_on_command_line": explicit, "not_taken": list(ARGS_FROM_SKIP),
           "saved_but_unknown_to_this_harness": unknown}
    print(f"[args-from] {path} (written by harness {saved.get('harness_version')}): {len(taken)} options taken: "
          + json.dumps(taken, default=str, sort_keys=True), flush=True)
    print(f"[args-from] explicit on this command line (kept): {json.dumps(explicit, default=str, sort_keys=True)}; "
          f"never taken: {list(ARGS_FROM_SKIP)}" + (f"; saved but unknown here: {unknown}" if unknown else ""),
          flush=True)
    return rec


def explicit_cli(argv=None) -> dict:
''')
sub('''        return 0
    if args.smoke:
        apply_smoke_defaults(args)
''', '''        return 0
    if getattr(args, "args_from", None):
        apply_args_from(args, explicit_cli(argv), args.args_from)
        args.harness_version = HARNESS_VERSION
    if args.smoke:
        apply_smoke_defaults(args)
''')

open(DST, "w", encoding="utf-8", newline="\r\n").write(t)
print("ok", DST, len(t))
