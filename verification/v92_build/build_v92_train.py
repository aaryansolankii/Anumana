"""build_v92_train.py -- apply the v9.2 changes to the pristine v9.1 train.py.
Re-runnable: reads v91_ref/train.py (sha checked), writes v92/train.py (CRLF)."""
import hashlib
SRC, DST = "v91_ref/train.py", "v92/train.py"
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest() == "f760559f4c32113fb0ded526d659783f7819c3878a8a566513e467b982b5b9f0", "not the v9.1 train.py"
t = raw.decode("utf-8").replace("\r\n", "\n")
n_edits = 0


def sub(old, new, count=1):
    global t, n_edits
    assert t.count(old) == count, f"expected {count} occurrence(s), found {t.count(old)}: {old[:90]!r}"
    t = t.replace(old, new)
    n_edits += 1


def cut(start, end, new, sha8):
    """Replace t[start:end) (anchors must be unique; the removed text is hash-checked)."""
    global t, n_edits
    assert t.count(start) == 1 and t.count(end) == 1, (start[:60], t.count(start), end[:60], t.count(end))
    i, j = t.index(start), t.index(end)
    assert i < j
    got = hashlib.sha256(t[i:j].encode("utf-8")).hexdigest()[:8]
    assert got == sha8, f"removed block changed: {got} != {sha8}"
    t = t[:i] + new + t[j:]
    n_edits += 1


# ---- E1: header ---------------------------------------------------------------
sub('''=============================================================================
v9.1 -- ONE NEW ARM, NOTHING ELSE CHANGES.''',
'''=============================================================================
v9.2 -- PER-EXAMPLE SCORING AND --rescore (experiment 1 of research_v10.md).
No model, task, loss or training-stream change; every v9.1 arm is bit-identical.

  * Under unit weights the toy answer is z_y + P(x->y) * (v - z_x) mod K, P =
    the number of directed x->y paths: the task is path counting. `path_stats`
    computes, from the MODEL-INPUT TOKENS of one example (label space, pure
    Python, nothing after the queried variable is read): P, the longest path
    L, the shortest path (the hop stratum), delta = v - z_x, the copy answer
    z_y, the SINGLE-SHIFT answer z_y + delta for any descendant ("reachable,
    so shift once": ignores multiplicity), and the truncated answers
    z_y + P_{<=k} * delta for k = 1..6 (paths of at most k edges). With shown
    weights P_{<=k} is the weighted path sum, so the identity still holds.
    P counts the empty path, so a self query has P = 1, L = 0.
  * Every fixed eval set carries these per example. Eval rows gain the strata
    P=0, P=1, P=2, P>=3 beside the hop strata (metric `answer` only) and a
    `single_shift` metric: the heuristic's accuracy on each stratum, printed
    and reported beside the copy baseline and the oracle ceiling. The CSV
    COLUMNS are unchanged (new rows, not new columns), so v9.2 appends to
    v9 / v9.1 eval files and --report reads all three.
  * MultiPathEvalSet: a fixed set (own seed) with >= 400 queries of P >= 2 in
    each of hop1 / hop2 / hop3plus, where the single-shift answer is wrong
    unless P = 1 mod K or delta = 0. Metrics `answer_multipath` /
    `single_shift_multipath`. Scored by --rescore; --eval-multipath adds it
    to the evals of a training run.
  * --rescore CKPT...: evaluation only. Rebuilds the checkpoint's model from
    its saved arguments, runs the causality probe and the oracle guard, scores
    the run's own fixed sets (so the `answer` rows reproduce its final eval,
    which is checked against the run's eval CSV when that is found), the
    multi-path set and any further --eval-vars worlds that fit the checkpoint's
    vocabulary (--eval-vars 8: a smaller world, every token trained, every
    positional offset moved), and writes eval rows, a per-example CSV, an
    error-decomposition table and, for the clean looped arms, a per-pass
    readout table with an untrained-model control. Nothing is trained and
    the checkpoint and its run directory are not written to.
  * Per-pass readout (looped_clean, looped_clean_ws): coda + final norm + head
    applied to the state after each pass of the SAME R-pass forward, scored
    against the gold answer, the truncated answers, single shift and copy.
    This is not --eval-loops r, which runs r passes with the branch scaled by
    1/r: a different computation for r < R. --rescore reports both.

=============================================================================
v9.1 -- ONE NEW ARM, NOTHING ELSE CHANGES.''')

# ---- E2: constants -------------------------------------------------------------
sub('''HARNESS_VERSION = "v9.1"
''', '''HARNESS_VERSION = "v9.2"
''')
sub('''CAUSAL_HARNESS_VERSIONS = ("v8", "v9", "v9.1")
''', '''CAUSAL_HARNESS_VERSIONS = ("v8", "v9", "v9.1", "v9.2")
''')
sub('''REPORT_HARNESS_VERSIONS = ("v9", "v9.1")
''', '''REPORT_HARNESS_VERSIONS = ("v9", "v9.1", "v9.2")      # v9.2 adds rows (strata, baselines), no column
''')
sub('''LOOPED_WS_DEFAULT_SLOTS = 8
''', '''LOOPED_WS_DEFAULT_SLOTS = 8
# v9.2: path-count strata (P counts the empty path: self queries have P = 1),
# truncated-path targets z_y + P_{<=k} * delta for k = 1..PATH_K_MAX, and the
# fixed multi-path eval set
P_STRATA = ("P=0", "P=1", "P=2", "P>=3")
L_STRATA = ("L=0", "L=1", "L=2", "L=3", "L=4", "L>=5")
PATH_K_MAX = 6
MULTIPATH_PER_STRATUM = 400
MULTIPATH_SEED = 92_000_001
''')

# ---- E3: SCMWorld.path_stats ----------------------------------------------------
sub('''        return (torch.tensor(pred, dtype=torch.long),
                torch.tensor(chain_ok, dtype=torch.bool) if self.cot else None)
''', '''        return (torch.tensor(pred, dtype=torch.long),
                torch.tensor(chain_ok, dtype=torch.bool) if self.cot else None)

    def path_stats(self, batch: dict, k_max: int = PATH_K_MAX) -> dict:
        """v9.2: per-example path statistics, read from the MODEL INPUT tokens
        only (the oracle's input; see `path_stats`). -> dict of (B,) long
        tensors, plus `trunc` and `p_le` of shape (B, k_max)."""
        spec = self.token_spec()
        rows = self.oracle_input(batch["input_ids"], batch["ans_cue"]).tolist()
        st = [path_stats(spec, r, k_max) for r in rows]
        out = {k: torch.tensor([s[k] for s in st], dtype=torch.long)
               for k in ("P", "L", "hop", "delta", "copy", "single", "exact", "S", "x", "y", "v", "z_x", "n_edges")}
        out["trunc"] = torch.tensor([s["trunc"] for s in st], dtype=torch.long).reshape(len(st), k_max)
        out["p_le"] = torch.tensor([s["p_le"] for s in st], dtype=torch.long).reshape(len(st), k_max)
        return out
''')

# ---- E4: module-level path_stats -------------------------------------------------
sub('''def identifiability_report(world: "SCMWorld", seed: int = 12345, n: int = 2048,
''', '''def path_stats(spec: TokenSpec, tokens, k_max: int = PATH_K_MAX) -> dict:
    """v9.2. Path statistics of ONE model input (a list of token ids), in LABEL
    space: the variable indices are the ones written in the tokens, so it is
    valid under --hide-order. Pure Python; parses by marker tokens exactly as
    the oracle does and reads nothing after the queried variable.

    For a linear additive mechanism an intervention do(x = v) shifts y by
    delta = v - z_x times the sum, over directed x->y paths, of the product of
    the edge weights on the path. With unit weights that sum is the PATH COUNT:

        answer = z_y + P(x->y) * delta   (mod K).

    Returned (ints):
      P        number of directed x->y paths, counting the empty path when
               y == x (so self queries have P = 1 and non-descendants P = 0)
      L        longest x->y path in edges (0 for self, -1 when there is none):
               the number of sequential propagation rounds the query needs
      hop      shortest x->y path (-1 when there is none): the hop stratum
      delta    (v - z_x) mod K; 0 is a null intervention
      copy     z_y, the copy-the-observed-value answer
      single   the SINGLE-SHIFT answer: z_y + delta for any descendant (and
               self), z_y otherwise -- "reachable, so shift once"
      S        weighted path sum mod K (= P mod K under unit weights; -1 when
               the weights are hidden)
      exact    z_y + S * delta mod K (the answer; -1 when the weights are hidden)
      trunc    [z_y + S_{<=k} * delta mod K for k = 1..k_max]: the answer a
               computation limited to paths of at most k edges would give
      p_le     [number of x->y paths with at most k edges, k = 1..k_max]
      x, y, v, z_x, n_edges
    """
    p = oracle_parse(spec, tokens)
    n, K, x, y, v, obs = p["n"], spec.K, p["x"], p["y"], p["v"], p["obs"]
    weighted = spec.edge_weights != "hidden"
    children = [[] for _ in range(n)]
    indeg = [0] * n
    for a, b, w in p["edges"]:
        children[a].append((b, w if weighted else 1))
        indeg[b] += 1
    ready = [j for j in range(n) if indeg[j] == 0]
    order = []
    while ready:                                   # any topological order of the labelled graph
        j = ready.pop()
        order.append(j)
        for c, _ in children[j]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
    if len(order) != n:
        raise ValueError("the edge list is cyclic")
    # cnt[j][l]: number of x->j paths with exactly l edges; wsm[j][l]: the sum
    # over those paths of the product of their edge weights, mod K
    cnt = [[0] * n for _ in range(n)]
    wsm = [[0] * n for _ in range(n)]
    cnt[x][0] = wsm[x][0] = 1
    for j in order:
        cj, wj = cnt[j], wsm[j]
        if not any(cj):
            continue
        for c, w in children[j]:
            cc, wc = cnt[c], wsm[c]
            for l in range(n - 1):
                if cj[l]:
                    cc[l + 1] += cj[l]
                    wc[l + 1] = (wc[l + 1] + wj[l] * w) % K
    by_len = cnt[y]
    lengths = [l for l in range(n) if by_len[l]]
    P = sum(by_len)
    delta = (v - obs[x]) % K
    zy = obs[y]
    S = (sum(wsm[y]) % K) if weighted else -1
    return {"P": P, "L": max(lengths) if lengths else -1, "hop": min(lengths) if lengths else -1,
            "delta": delta, "copy": zy, "single": (zy + (delta if P > 0 else 0)) % K,
            "S": S, "exact": ((zy + S * delta) % K) if weighted else -1,
            "trunc": [((zy + (sum(wsm[y][:k + 1]) % K) * delta) % K) if weighted else -1
                      for k in range(1, k_max + 1)],
            "p_le": [sum(by_len[:k + 1]) for k in range(1, k_max + 1)],
            "x": x, "y": y, "v": v, "z_x": obs[x], "n_edges": len(p["edges"])}


def identifiability_report(world: "SCMWorld", seed: int = 12345, n: int = 2048,
''')

# ---- E5: StratifiedEvalSet: baselines moved into a method, path statistics added ----
sub('''        self.n = int(self.data["hop"].shape[0])
        # analytic chance floor and empirical copy baseline per stratum
        obs_at_q = self.data["obs_values"][torch.arange(self.n), self.data["query"]]
        copy_hit = (obs_at_q == self.data["answer"]).float()
        self.copy_baseline = {nm: float(copy_hit[self.strat == i].mean()) if self.counts[nm] else float("nan")
                              for i, nm in enumerate(self.names)}
        self.chance = 1.0 / world.K
        # v9: what a perfect reader of the MODEL INPUT scores on this very set
        o_pred, chain_ok = world.oracle_answers(self.data, n_samples=oracle_samples, seed=seed)
        o_hit = (o_pred == self.data["answer"]).float()
        self.oracle_ceiling = {nm: float(o_hit[self.strat == i].mean()) if self.counts[nm] else float("nan")
                               for i, nm in enumerate(self.names)}
        self.oracle_ceiling_all = float(o_hit.mean())
        self.oracle_chain = None
        if chain_ok is not None:                    # CoT: are the chain TARGETS determined too?
            self.oracle_chain = {nm: float(chain_ok[self.strat == i].float().mean()) if self.counts[nm]
                                 else float("nan") for i, nm in enumerate(self.names)}
            self.oracle_chain_all = float(chain_ok.float().mean())

    def batches(self, batch: int, device):
''', '''        self.n = int(self.data["hop"].shape[0])
        self._baselines(oracle_samples, seed)

    def _baselines(self, oracle_samples: int, seed: int) -> None:
        """Per-stratum floors and ceilings of this fixed set (the v9.1 block,
        moved here unchanged so MultiPathEvalSet shares it) and, v9.2, the
        per-example path statistics, the P strata and the single-shift baseline."""
        world = self.world
        # analytic chance floor and empirical copy baseline per stratum
        obs_at_q = self.data["obs_values"][torch.arange(self.n), self.data["query"]]
        copy_hit = (obs_at_q == self.data["answer"]).float()
        self.copy_baseline = {nm: float(copy_hit[self.strat == i].mean()) if self.counts[nm] else float("nan")
                              for i, nm in enumerate(self.names)}
        self.chance = 1.0 / world.K
        # v9: what a perfect reader of the MODEL INPUT scores on this very set
        o_pred, chain_ok = world.oracle_answers(self.data, n_samples=oracle_samples, seed=seed)
        o_hit = (o_pred == self.data["answer"]).float()
        self.oracle_ceiling = {nm: float(o_hit[self.strat == i].mean()) if self.counts[nm] else float("nan")
                               for i, nm in enumerate(self.names)}
        self.oracle_ceiling_all = float(o_hit.mean())
        self.oracle_chain = None
        if chain_ok is not None:                    # CoT: are the chain TARGETS determined too?
            self.oracle_chain = {nm: float(chain_ok[self.strat == i].float().mean()) if self.counts[nm]
                                 else float("nan") for i, nm in enumerate(self.names)}
            self.oracle_chain_all = float(chain_ok.float().mean())
        # v9.2: path statistics from the model-input tokens; P strata; single shift
        self.path = world.path_stats(self.data)
        self.pnames = list(P_STRATA)
        self.pstrat = self.path["P"].clamp(max=len(P_STRATA) - 1)
        self.pcounts = {nm: int((self.pstrat == i).sum()) for i, nm in enumerate(self.pnames)}
        self.single_hit = (self.path["single"] == self.data["answer"]).float()

        def mean(hit, m):
            return float(hit[m].mean()) if bool(m.any()) else float("nan")
        self.single_shift = {nm: mean(self.single_hit, self.strat == i) for i, nm in enumerate(self.names)}
        self.single_shift_all = float(self.single_hit.mean())
        self.copy_baseline_p = {nm: mean(copy_hit, self.pstrat == i) for i, nm in enumerate(self.pnames)}
        self.oracle_ceiling_p = {nm: mean(o_hit, self.pstrat == i) for i, nm in enumerate(self.pnames)}
        self.single_shift_p = {nm: mean(self.single_hit, self.pstrat == i) for i, nm in enumerate(self.pnames)}

    def baselines(self, nm: str) -> Tuple[float, float, float]:
        """(copy baseline, oracle ceiling, single-shift accuracy) of the stratum
        `nm`: 'all', a hop stratum or a P stratum. 'all' keeps the v9.1 copy
        figure (the mean of the hop strata's copy baselines)."""
        if nm == "all":
            return (float(np.nanmean(list(self.copy_baseline.values()))), self.oracle_ceiling_all,
                    self.single_shift_all)
        if nm in self.copy_baseline:
            return self.copy_baseline[nm], self.oracle_ceiling[nm], self.single_shift[nm]
        return self.copy_baseline_p[nm], self.oracle_ceiling_p[nm], self.single_shift_p[nm]

    def batches(self, batch: int, device):
''')

sub('''            row[f"{prefix}chance_{nm}"] = f"{self.chance:.4f}"
        return row


def _hungarian(cost: List[List[float]]) -> List[int]:
''', '''            row[f"{prefix}chance_{nm}"] = f"{self.chance:.4f}"
        return row


class MultiPathEvalSet(StratifiedEvalSet):
    """v9.2: a FIXED set of MULTI-PATH queries: at least `n_per` examples with
    P >= 2 directed x->y paths in each of hop1 / hop2 / hop3plus, drawn from
    the world's own generator under a seed of its own (independent of the
    training seed and of --eval-seed).

    Why: on the standard set 61-78% of hop queries have exactly one path, and
    "reachable, so shift once" answers those without counting anything
    (single-shift accuracy 0.82 / 0.69 / 0.72 at N=12, unit weights). On this
    set that heuristic is right only when P = 1 mod K or the intervention is
    null, so accuracy here measures summation over paths. P is computed from
    the model-input tokens (`path_stats`), like every other statistic of the
    set. Strata are the hop strata; nondesc and self are empty by construction.
    """

    def __init__(self, world: "SCMWorld", n_per: int = MULTIPATH_PER_STRATUM, seed: int = MULTIPATH_SEED,
                 batch: int = 512, max_draws: int = 20000, oracle_samples: int = 64, p_min: int = 2):
        self.world = world
        self.names = SCMWorld.stratum_names()
        self.p_min = p_min
        rng = np.random.default_rng(seed)
        keep = {k: [] for k in ("input_ids", "A", "obs_values", "query", "answer", "hop", "do_node",
                                "do_value", "ans_cue", "chain_len")}
        counts = np.zeros(len(self.names), dtype=np.int64)
        target = np.array([0, 0, n_per, n_per, n_per])
        self.draws = 0
        for _ in range(max_draws):
            b = world.sample(rng, batch)
            self.draws += batch
            strat = SCMWorld.strata(b["hop"]).numpy()
            cand = np.nonzero((counts < target)[strat])[0]        # hop >= 1, stratum still short
            if len(cand) == 0:
                continue
            ci = torch.from_numpy(cand)
            P = world.path_stats({"input_ids": b["input_ids"][ci], "ans_cue": b["ans_cue"][ci]})["P"].numpy()
            sel = cand[P >= p_min]
            if len(sel) == 0:
                continue
            si = torch.from_numpy(sel)
            for k in keep:
                keep[k].append(b[k][si])
            counts += np.bincount(strat[sel], minlength=len(self.names))
            if (counts >= target).all():
                break
        if not keep["hop"]:
            raise RuntimeError(f"MultiPathEvalSet N={world.N}: no query with P >= {p_min} in {self.draws:,} draws")
        self.data = {k: torch.cat(v, 0) for k, v in keep.items()}
        self.strat = SCMWorld.strata(self.data["hop"])
        self.counts = {nm: int((self.strat == i).sum()) for i, nm in enumerate(self.names)}
        short = {nm: c for nm, c, tg in zip(self.counts, self.counts.values(), target) if c < tg}
        if short:
            print(f"  [eval] WARNING multi-path set N={world.N}: strata below the {n_per} floor after "
                  f"{self.draws:,} draws: {short}", flush=True)
        self.n = int(self.data["hop"].shape[0])
        self._baselines(oracle_samples, seed)
        assert int(self.path["P"].min()) >= p_min and int(self.path["hop"].min()) >= 1


def _hungarian(cost: List[List[float]]) -> List[int]:
''')

# ---- E6: LoopedClean.forward: optional per-pass readout ---------------------------
sub('''    def forward(self, input_ids: torch.Tensor, n_steps: Optional[int] = None, **_) -> dict:
        B, T = input_ids.shape
        R = int(n_steps or self.r_max)
        if not self.loop_extrapolable:
            R = min(R, self.r_max)
        x = self.embed(input_ids)
        cos, sin = self.rope.get(T)
        mask = causal_mask(T, x.device, x.dtype)
        s = self._stack(self.prelude, x, cos, sin, mask)
        state_rms = [float(s.detach().float().pow(2).mean().sqrt())]
        upd_rms = []
        ws = self._loop_begin(B, x)
''', '''    def forward(self, input_ids: torch.Tensor, n_steps: Optional[int] = None,
                pass_readout_pos: Optional[torch.Tensor] = None, **_) -> dict:
        """pass_readout_pos (v9.2, evaluation only): a (B,) tensor of positions.
        When given, the state after EVERY pass of this same forward is also put
        through coda + final norm + head and its logits at those positions are
        returned as out["pass_logits"], shape (R, B, V). The last entry is the
        model's own logits there. Nothing else in the forward changes."""
        B, T = input_ids.shape
        R = int(n_steps or self.r_max)
        if not self.loop_extrapolable:
            R = min(R, self.r_max)
        x = self.embed(input_ids)
        cos, sin = self.rope.get(T)
        mask = causal_mask(T, x.device, x.dtype)
        s = self._stack(self.prelude, x, cos, sin, mask)
        state_rms = [float(s.detach().float().pow(2).mean().sqrt())]
        upd_rms = []
        pass_states = [] if pass_readout_pos is not None else None
        ws = self._loop_begin(B, x)
''')
sub('''            s = s + upd
            upd_rms.append(float(upd.detach().float().pow(2).mean().sqrt()))
            state_rms.append(float(s.detach().float().pow(2).mean().sqrt()))
        with torch.no_grad():
            sn = F.normalize(s.detach().float(), dim=-1)
''', '''            s = s + upd
            if pass_states is not None:
                pass_states.append(s)
            upd_rms.append(float(upd.detach().float().pow(2).mean().sqrt()))
            state_rms.append(float(s.detach().float().pow(2).mean().sqrt()))
        with torch.no_grad():
            sn = F.normalize(s.detach().float(), dim=-1)
''')
sub('''        out.update(self._loop_report(ws))
        return out

    def loss(self, out: dict, targets: torch.Tensor, lm_override=None, **_) -> dict:
        if lm_override is not None:
            lm = lm_override[0]
''', '''        out.update(self._loop_report(ws))
        if pass_states is not None:
            ar = torch.arange(B, device=s.device)
            out["pass_logits"] = torch.stack([
                self.lm_head(self.final_norm(self._stack(self.coda, sr, cos, sin, mask))[ar, pass_readout_pos])
                for sr in pass_states])
        return out

    def loss(self, out: dict, targets: torch.Tensor, lm_override=None, **_) -> dict:
        if lm_override is not None:
            lm = lm_override[0]
''')

# ---- E7: run_one: optional multi-path set, baselines printed, call sites ------------
sub('''        print("  [eval] fixed sets: " + "; ".join(
            f"N={n}: {es.n} ex, strata {es.counts} ({es.draws:,} draws)" for n, es in eval_sets.items()), flush=True)
''', '''        print("  [eval] fixed sets: " + "; ".join(
            f"N={n}: {es.n} ex, strata {es.counts} ({es.draws:,} draws)" for n, es in eval_sets.items()), flush=True)
        for n, es in eval_sets.items():
            print(f"  [eval] N={n} path-count strata {es.pcounts}; single-shift baseline "
                  + "  ".join(f"{nm} {es.single_shift[nm]:.3f}" for nm in es.names if es.counts[nm])
                  + "  (copy " + "  ".join(f"{nm} {es.copy_baseline[nm]:.3f}" for nm in es.names if es.counts[nm])
                  + ")", flush=True)
    mp_sets = {}
    if task == "toy" and args.eval_per_stratum > 0 and getattr(args, "eval_multipath", False):
        mp = MultiPathEvalSet(world, n_per=args.multipath_per_stratum, seed=args.multipath_seed,
                              oracle_samples=args.oracle_samples)
        mp_sets[world.N] = mp
        print(f"  [eval] multi-path set (P >= 2, seed {args.multipath_seed}): {mp.n} ex, strata "
              f"{ {k: v for k, v in mp.counts.items() if v} } ({mp.draws:,} draws); single-shift baseline "
              + "  ".join(f"{nm} {mp.single_shift[nm]:.3f}" for nm in mp.names if mp.counts[nm]), flush=True)
        if world.edge_weights != "hidden" and mp.oracle_ceiling_all < 1.0:
            raise SystemExit(f"[identifiability] {arm}: the token-only oracle scores {mp.oracle_ceiling_all:.4f} "
                             f"on the multi-path set; refusing to train.")
''')
sub('''            rows_ = run_stratified_eval(model, eval_sets, args.toy_vars, arm, cfg, args,
                                        interv, device, start_step - 1, seed, meta)
''', '''            rows_ = run_stratified_eval(model, eval_sets, args.toy_vars, arm, cfg, args,
                                        interv, device, start_step - 1, seed, meta, mp_sets=mp_sets)
''')
sub('''            rows = run_stratified_eval(model, eval_sets, args.toy_vars, arm, cfg, args,
                                       interv, device, step_now, seed, meta)
''', '''            rows = run_stratified_eval(model, eval_sets, args.toy_vars, arm, cfg, args,
                                       interv, device, step_now, seed, meta, mp_sets=mp_sets)
''')
sub('''                    and er["stratum"] != "all" and er["acc"] >= args.target_acc
''', '''                    and er["stratum"] != "all" and er["stratum"] not in P_STRATA
                    and er["acc"] >= args.target_acc
''')

# ---- E8: run_stratified_eval ----------------------------------------------------------
cut('''def run_stratified_eval(model, eval_sets: dict, train_n: int, arm: str, cfg, args,
''', '''@torch.no_grad()
def run_procedural_eval(''', '''def run_stratified_eval(model, eval_sets: dict, train_n: int, arm: str, cfg, args,
                        interv, device, step: int, seed: int, meta: dict,
                        mp_sets: Optional[dict] = None, collect: Optional[dict] = None) -> List[dict]:
    """Long format: one row per (eval world, n_loops, metric, stratum) plus an
    'all' row. Non-CoT arms report metric 'answer'. dense_cot also reports
    'answer_gold_chain' (the gold chain teacher-forced: its upper bound),
    'chain_step_tf' / 'chain_step_free' (per-step chain accuracy, teacher-
    forced and free-running; n = chain steps, which are not independent, so
    their Wilson intervals are optimistic) and 'chain_exact_free'.

    v9.2. Every v9.1 row is produced unchanged. Added, with the same columns:
      * metric 'answer' also on the path-count strata P=0 / P=1 / P=2 / P>=3;
      * metric 'single_shift': the accuracy of the single-shift HEURISTIC (not
        of the model) on every stratum, once per set (n_loops blank);
      * `mp_sets` ({N: MultiPathEvalSet}): the same two metrics on the multi-
        path set, named 'answer_multipath' / 'single_shift_multipath'.
    `collect` (a dict) receives the predicted answer of every example:
    collect[(set label, N, n_loops)] = (n,) long tensor, in set order."""
    was_training = model.training
    model.eval()
    rows = []
    loop_list = list(args.eval_loops or [args.r]) if arm in LOOPED_ARMS else [None]
    jobs = [(n, es, "") for n, es in eval_sets.items()] + \\
           [(n, es, "_multipath") for n, es in (mp_sets or {}).items()]
    for n, es, sfx in jobs:
        w = es.world
        base0 = {"step": step, "examples_seen": (step + 1) * args.batch, "arm": arm, "seed": seed,
                 "lr": args.lr, "train_vars": train_n, "eval_vars": n, "ood": int(n != train_n),
                 "edge_order": args.edge_order, "hide_order": int(args.hide_order),
                 "edge_weights": w.edge_weights,
                 "train_loops": args.r if arm in LOOPED_ARMS else "",
                 "train_rebalance": int(args.train_rebalance), "train_strata": args.train_strata,
                 "residual_init": args.residual_init, "loop_embed": meta.get("loop_embed", ""),
                 "n_slots": meta.get("n_slots", ""), "pos_enc": args.pos_enc, "out_init": args.out_init,
                 "toy_supervision": args.toy_supervision, "harness": HARNESS_VERSION,
                 "tokens_per_example": meta.get("tokens_per_example", w.seq_len),
                 "chain_tokens": meta.get("chain_tokens_per_example", w.chain_len),
                 "params": meta.get("params", ""), "flops_per_example": meta.get("flops_per_example", "")}
        p_views = [(nm, es.pstrat == i) for i, nm in enumerate(es.pnames)]
        for n_loops in loop_list:
            acc = {k: [] for k in ("answer", "answer_gold_chain", "chain_exact_free")}
            steps = {k: [] for k in ("chain_step_tf", "chain_step_free")}
            n_steps_all, strata, preds = [], [], []
            for b, st in es.batches(args.eval_batch, device):
                if w.cot:
                    pred, gen = _generate_chain(model, b["input_ids"], w, arm, cfg, args, interv, n_loops)
                    acc["answer"].append((pred == b["answer"]).long().cpu())
                    pg = _answer_predictions(model, b, w, arm, cfg, args, interv, n_loops, protocol="gold")
                    acc["answer_gold_chain"].append((pg == b["answer"]).long().cpu())
                    tf, fr, ns, ex = _chain_step_scores(model, b, w, arm, cfg, args, gen, n_loops)
                    steps["chain_step_tf"].append(tf.cpu()); steps["chain_step_free"].append(fr.cpu())
                    n_steps_all.append(ns.cpu()); acc["chain_exact_free"].append(ex.long().cpu())
                else:
                    pred = _answer_predictions(model, b, w, arm, cfg, args, interv, n_loops)
                    acc["answer"].append((pred == b["answer"]).long().cpu())
                preds.append(pred.cpu())
                strata.append(st.cpu())
            strata = torch.cat(strata)
            if collect is not None:
                collect[(sfx.lstrip("_") or "standard", n, n_loops)] = torch.cat(preds)
            base = {**base0, "n_loops": "" if n_loops is None else n_loops}
            series = {k: (torch.cat(v), None) for k, v in acc.items() if v}
            if w.cot:
                ns_all = torch.cat(n_steps_all)
                series.update({k: (torch.cat(v), ns_all) for k, v in steps.items()})
            for metric, (hit, denom) in series.items():
                is_step = denom is not None
                views = [("all", torch.ones_like(strata, dtype=torch.bool))] + \\
                        [(nm, strata == i) for i, nm in enumerate(es.names)]
                if metric == "answer":
                    views += p_views
                for nm, msk in views:
                    cnt_ex = int(msk.sum())
                    if cnt_ex == 0:
                        continue
                    k = int(hit[msk].sum())
                    cnt = int(denom[msk].sum()) if is_step else cnt_ex
                    lo, hi = wilson_interval(k, cnt)
                    ss = None
                    if metric.startswith("answer"):
                        cb, oc, ss = es.baselines(nm)
                    else:
                        cb = ""             # chain metrics: is the gold CHAIN determined by the input?
                        oc = "" if es.oracle_chain is None else (es.oracle_chain_all if nm == "all"
                                                                 else es.oracle_chain[nm])
                    rows.append({**base, "metric": metric + sfx, "stratum": nm, "n": cnt, "acc": k / max(1, cnt),
                                 "wilson_lo": lo, "wilson_hi": hi, "copy_baseline": cb, "chance": es.chance,
                                 "oracle_ceiling": oc, "single_shift": ss})
        # the single-shift HEURISTIC on the same examples: model-independent, one row per stratum
        for nm, msk in [("all", torch.ones_like(es.strat, dtype=torch.bool))] + \\
                       [(nm, es.strat == i) for i, nm in enumerate(es.names)] + p_views:
            cnt = int(msk.sum())
            if cnt == 0:
                continue
            k = int(es.single_hit[msk].sum())
            lo, hi = wilson_interval(k, cnt)
            cb, oc, ss = es.baselines(nm)
            rows.append({**base0, "n_loops": "", "metric": "single_shift" + sfx, "stratum": nm, "n": cnt,
                         "acc": k / cnt, "wilson_lo": lo, "wilson_hi": hi, "copy_baseline": cb,
                         "chance": es.chance, "oracle_ceiling": oc, "single_shift": ss})
    if was_training:
        model.train()
    return rows


''', "1494eb6a")

# ---- E9: print_eval_summary --------------------------------------------------------------
cut('''def print_eval_summary(rows: List[dict], eval_sets: dict, train_n: int, r: int) -> None:
''', '''EVAL_FIELDS = ["step", "examples_seen",''', '''def print_eval_summary(rows: List[dict], eval_sets: dict, train_n: int, r: int) -> None:
    """Every accuracy printed beside its stratum's copy baseline (the floor),
    the single-shift heuristic (v9.2) and the token-only oracle's accuracy on
    the same examples (the ceiling). Hop strata on one line, path-count strata
    on the next; the multi-path set, when scored, on its own lines."""
    hop_names = ["all"] + SCMWorld.stratum_names()

    def cell(x):
        ss = x.get("single_shift")
        return (f"{x['stratum']} {x['acc']:.3f} (copy {x['copy_baseline']:.2f}, "
                + (f"shift {ss:.2f}, " if ss is not None else "")
                + f"oracle {x['oracle_ceiling']:.2f}, n={x['n']})")
    for n in eval_sets:
        for metric in ("answer", "answer_gold_chain", "answer_multipath"):
            sel = [x for x in rows if x["eval_vars"] == n and x["metric"] == metric
                   and x["n_loops"] in ("", r)]
            if not sel:
                continue
            print(f"      [eval] N={n} {metric:<17s} " + "  ".join(
                cell(x) for x in sel if x["stratum"] in hop_names), flush=True)
            by_p = [x for x in sel if x["stratum"] in P_STRATA]
            if by_p:
                print(f"      [eval] N={n} {(metric + ' by P'):<17s} " + "  ".join(cell(x) for x in by_p),
                      flush=True)


''', "ec3b81f6")

# ---- E10: parser -----------------------------------------------------------------------------
sub('''                   help="write LOG_DIR/results_<task>.md from the eval CSVs there and exit")
''', '''                   help="write LOG_DIR/results_<task>.md from the eval CSVs there and exit")

    g = p.add_argument_group("v9.2: per-example rescoring of existing checkpoints (evaluation only)")
    g.add_argument("--rescore", nargs="+", default=None, metavar="CKPT",
                   help="rescore toy checkpoint(s) written by v8 or later: no training. The model is rebuilt "
                        "from the checkpoint's saved arguments; only --eval-vars, --eval-per-stratum, "
                        "--eval-seed, --eval-max-draws, --eval-batch, --eval-loops, --oracle-samples, "
                        "--multipath-per-stratum, --multipath-seed, --device, --rescore-out, "
                        "--rescore-run-log and --no-untrained-control are read from this command line. "
                        "--eval-vars ADDS worlds to the run's own sizes. Writes eval_<tag>.csv, "
                        "examples_<tag>.csv, cells_<tag>.csv, passes_<tag>.csv (clean looped arms), "
                        "rescore_<tag>.json and results_toy.md")
    g.add_argument("--rescore-out", default=None, metavar="DIR",
                   help="output directory of --rescore (default: <checkpoint dir>/../rescore_<harness>, i.e. "
                        "beside the run's checkpoints/ directory, on the same volume)")
    g.add_argument("--rescore-run-log", default=None, metavar="CSV",
                   help="--rescore: the run's own eval_<tag>.csv, read (never written) to check that the "
                        "rescored `answer` rows equal the run's eval at the checkpoint's step. Default: "
                        "looked for in the checkpoint's saved --log-dir and in <run dir>/logs")
    g.add_argument("--eval-multipath", action="store_true",
                   help="training runs: also score the fixed multi-path set (P >= 2 per hop stratum) at "
                        "every eval; rows carry metric answer_multipath / single_shift_multipath")
    g.add_argument("--multipath-per-stratum", type=int, default=MULTIPATH_PER_STRATUM,
                   help="minimum multi-path (P >= 2) examples in each of hop1 / hop2 / hop3plus "
                        "(--rescore: 0 skips the set)")
    g.add_argument("--multipath-seed", type=int, default=MULTIPATH_SEED,
                   help="seed of the fixed multi-path set; independent of --eval-seed and of the training seed")
    g.add_argument("--no-untrained-control", action="store_true",
                   help="--rescore: skip the untrained-model control of the per-pass readout")
''')

# ---- E11: main ---------------------------------------------------------------------------------
sub('''            print(f"\\nwrote {args.audit_out} ({len(rows)} rows)")
        return 0
''', '''            print(f"\\nwrote {args.audit_out} ({len(rows)} rows)")
        return 0
    if args.rescore is not None:
        dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                           else ("cpu" if args.device == "auto" else args.device))
        if dev.type == "cuda":
            # the numerics of a training run's own evals (set below for every cuda run)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        cli = explicit_cli(argv)
        for c in args.rescore:
            print(f"\\n== rescore {c}", flush=True)
            rescore_checkpoint(c, dev, cli, out_dir=args.rescore_out, run_log=args.rescore_run_log)
        return 0
''')

# ---- E12: write_report: the single-shift row ------------------------------------------------------
sub('''        for ev, nl, metric in groups:
            sel = [(k, r) for k, r in items if (k[1], k[2], k[3]) == (ev, nl, metric)]
''', '''        for ev, nl, metric in groups:
            if metric.startswith("single_shift"):
                continue                # a baseline: shown as a row of the matching answer table
            sel = [(k, r) for k, r in items if (k[1], k[2], k[3]) == (ev, nl, metric)]
''')
sub('''                lines.append("| copy baseline | | | | | " + " | ".join(cb.get(s, "") for s in strata) + " |")
''', '''                lines.append("| copy baseline | | | | | " + " | ".join(cb.get(s, "") for s in strata) + " |")
                ss_metric = "single_shift" + ("_multipath" if metric.endswith("_multipath") else "")
                ss = {k[4]: r["acc"] for k, r in items if k[1] == ev and k[3] == ss_metric}
                if ss:                  # v9.2: "reachable, so shift once" on the same examples
                    lines.append("| single shift | | | | | " + " | ".join(ss.get(s, "") for s in strata) + " |")
''')
sub('''             "observed-value baseline (the floor; chance is 1/K). The `oracle ceiling` row is the accuracy "
''', '''             "observed-value baseline (the floor; chance is 1/K). The `single shift` row (v9.2 rows only) is "
             "the accuracy of answering z_y + (v - z_x) for every descendant, which ignores path multiplicity: "
             "a model at that level has not shown path counting. The `oracle ceiling` row is the accuracy "
''')

# ---- E13: --rescore ----------------------------------------------------------------------------------
sub('''def write_report(log_dir, task: str = "toy") -> Optional[pathlib.Path]:
''', '''# ===========================================================================
# v9.2: --rescore. Evaluation only; per-example scoring of an existing checkpoint.
# ===========================================================================
RESCORE_OVERRIDES = ("eval_vars", "eval_per_stratum", "eval_seed", "eval_max_draws", "eval_batch",
                     "eval_loops", "oracle_samples", "multipath_per_stratum", "multipath_seed",
                     "no_untrained_control")
RESCORE_OWN_FLAGS = ("rescore", "rescore_out", "rescore_run_log", "device")
READOUT_ROUNDING_BOUND = 1e-4          # |pass-R readout logits - model logits|: kernel rounding only


def explicit_cli(argv=None) -> dict:
    """The options actually PRESENT on the command line. argparse cannot tell a
    default from an explicit value, and --rescore must take everything it was
    not explicitly given from the checkpoint."""
    p = build_parser()
    for act in p._actions:
        if act.dest != "help":
            act.default = argparse.SUPPRESS
    return vars(p.parse_args(argv))


def _write_csv(path: pathlib.Path, rows: List[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def _stratum_views(es) -> List[Tuple[str, torch.Tensor]]:
    """all, hop strata, path-count strata, longest-path strata of a fixed set."""
    L = es.path["L"]
    views = [("all", torch.ones_like(es.strat, dtype=torch.bool))]
    views += [(nm, es.strat == i) for i, nm in enumerate(es.names)]
    views += [(nm, es.pstrat == i) for i, nm in enumerate(es.pnames)]
    views += [(nm, (L == i) if i < len(L_STRATA) - 1 else (L >= i)) for i, nm in enumerate(L_STRATA)]
    return [(nm, m) for nm, m in views if bool(m.any())]


@torch.no_grad()
def pass_readouts(model, es, arm: str, cfg, args, device, interv=None) -> dict:
    """Per-pass readout of a clean looped arm on a fixed set: the state after
    each pass of the ordinary R-pass forward, through coda + final norm + head,
    read at the ANS cue. -> answers (R, n): argmax over the K VALUE tokens;
    is_value (R, n): whether the full-vocabulary argmax is a value token;
    final (n,): the model's own answer (the scoring rule of every eval: full-
    vocabulary argmax, clamped to the value range -- equal to the last pass's
    answer whenever the model's top token is a value token);
    last_pass_dlogit: max |pass-R readout logits - model logits|. The readout
    recomputes coda + norm + head for every pass, the last included, so this
    is kernel rounding (the head sees (B, D) instead of (B, T, D)); it must
    stay below READOUT_ROUNDING_BOUND."""
    w = es.world
    ans, isval, final, dmax = [], [], [], 0.0
    for b, _ in es.batches(args.eval_batch, device):
        x = w.model_input(b["input_ids"], b["ans_cue"])
        cue = b["ans_cue"].clamp(max=x.shape[1] - 1)
        out = model(x, **fwd_kwargs(arm, w, x, cfg, args, interv), pass_readout_pos=cue)
        pl = out["pass_logits"].float()                                   # (R, B, V)
        lg = out["logits"][torch.arange(x.shape[0], device=x.device), cue].float()
        dmax = max(dmax, float((pl[-1] - lg).abs().max()))
        ans.append(pl[..., w.VAL0:w.VAL0 + w.K].argmax(-1).cpu())
        top = pl.argmax(-1)
        isval.append(((top >= w.VAL0) & (top < w.VAL0 + w.K)).cpu())
        final.append((lg.argmax(-1) - w.VAL0).clamp(0, w.K - 1).cpu())
    return {"answers": torch.cat(ans, 1), "is_value": torch.cat(isval, 1), "final": torch.cat(final),
            "last_pass_dlogit": dmax}


def _pass_rows(base: dict, es, rd: dict) -> List[dict]:
    """Agreement of each pass's readout with each target, per stratum."""
    targets = {"answer": es.data["answer"], "single_shift": es.path["single"], "copy": es.path["copy"],
               "model_final": rd["final"]}
    if es.world.edge_weights != "hidden":
        for k in range(1, PATH_K_MAX + 1):
            targets[f"paths_le_{k}"] = es.path["trunc"][:, k - 1]
    rows = []
    views = _stratum_views(es)
    for r in range(rd["answers"].shape[0]):
        for tname, tgt in targets.items():
            hit = rd["answers"][r] == tgt
            for nm, m in views:
                n = int(m.sum())
                k = int(hit[m].sum())
                lo, hi = wilson_interval(k, n)
                rows.append({**base, "pass": r + 1, "target": tname, "stratum": nm, "n": n, "agree": k / n,
                             "wilson_lo": lo, "wilson_hi": hi,
                             "value_token_share": float(rd["is_value"][r][m].float().mean())})
    return rows


def _cell_rows(base: dict, es, pred: torch.Tensor) -> List[dict]:
    """Error decomposition: hop stratum x path-count stratum x (delta = 0 or
    not). For the wrong answers of a cell: the share equal to the single-shift
    answer and to the copy answer (an answer can equal both)."""
    ans, single, copy = es.data["answer"], es.path["single"], es.path["copy"]
    d0 = es.path["delta"] == 0
    rows = []
    for hi, hn in [(-1, "all")] + list(enumerate(es.names)):
        for pi, pn in [(-1, "all")] + list(enumerate(es.pnames)):
            for dz, dn in ((None, "all"), (True, "delta=0"), (False, "delta!=0")):
                m = torch.ones_like(d0)
                if hi >= 0:
                    m = m & (es.strat == hi)
                if pi >= 0:
                    m = m & (es.pstrat == pi)
                if dz is not None:
                    m = m & (d0 == dz)
                n = int(m.sum())
                if n == 0:
                    continue
                ok = pred[m] == ans[m]
                k, nw = int(ok.sum()), int((~ok).sum())
                lo, hi_ = wilson_interval(k, n)
                rows.append({**base, "hop_stratum": hn, "P_stratum": pn, "delta": dn, "n": n, "acc": k / n,
                             "wilson_lo": lo, "wilson_hi": hi_,
                             "single_shift_acc": float((single[m] == ans[m]).float().mean()),
                             "copy_acc": float((copy[m] == ans[m]).float().mean()),
                             "n_wrong": nw,
                             "wrong_eq_single_shift": float((pred[m][~ok] == single[m][~ok]).float().mean()) if nw else "",
                             "wrong_eq_copy": float((pred[m][~ok] == copy[m][~ok]).float().mean()) if nw else "",
                             "mean_L": float(es.path["L"][m].float().mean()),
                             "mean_P": float(es.path["P"][m].float().mean())})
    return rows


@torch.no_grad()
def _run_eval_check(rows: List[dict], run_csv: pathlib.Path, step: int) -> dict:
    """Compare the rescored `answer` rows with the RUN'S OWN eval rows at the
    checkpoint's step (read-only). Rows are matched on (eval_vars, n_loops,
    metric, stratum); only rows the run wrote are compared."""
    with open(run_csv, newline="", encoding="utf-8") as fh:
        theirs = [r for r in csv.DictReader(fh) if r.get("step") == str(step) and r.get("metric") == "answer"]
    mine = {(str(r["eval_vars"]), str(r["n_loops"]), r["metric"], r["stratum"]): r for r in rows}
    cmp, diff = 0, []
    for r in theirs:
        m = mine.get((r["eval_vars"], r["n_loops"], r["metric"], r["stratum"]))
        if m is None:
            continue
        cmp += 1
        if int(r["n"]) != int(m["n"]) or abs(float(r["acc"]) - float(m["acc"])) > 5e-5:
            diff.append({"eval_vars": r["eval_vars"], "n_loops": r["n_loops"], "stratum": r["stratum"],
                         "run_n": int(r["n"]), "run_acc": float(r["acc"]), "rescore_n": int(m["n"]),
                         "rescore_acc": round(float(m["acc"]), 4),
                         "examples_differing": round(abs(float(r["acc"]) - float(m["acc"])) * int(m["n"]), 1)})
    return {"run_log": str(run_csv), "step": step, "rows_in_run_log_at_step": len(theirs), "rows_compared": cmp,
            "rows_identical": cmp - len(diff), "differences": diff}


@torch.no_grad()
def rescore_checkpoint(path: str, device, cli: Optional[dict] = None, out_dir: Optional[str] = None,
                       run_log: Optional[str] = None) -> dict:
    """--rescore: load a toy checkpoint and EVALUATE it; nothing is trained and
    neither the checkpoint nor its run directory is written to.

    The model, the task format and the vocabulary are rebuilt from the
    checkpoint's saved arguments. `cli` (the options explicitly given on the
    command line) may override RESCORE_OVERRIDES only. Scored:
      * the run's own fixed sets (same --eval-seed / --eval-per-stratum), so
        the `answer` rows on the hop strata reproduce the run's final eval;
      * any further --eval-vars world that fits the checkpoint's vocabulary. A SMALLER
        world (--eval-vars 8 for a model trained at 12) uses only trained
        variable tokens while every positional offset differs from training;
      * the fixed multi-path set at the training size;
      * clean looped arms: every --eval-loops count (default 1..R; a run of r
        passes with the branch scaled by 1/r) and the per-pass readout of the
        R-pass forward, for the checkpoint and for an untrained model of the
        same architecture (the control: its readout must sit at the baselines).
    Guards as in training: the causality probe must return exactly 0.0 and the
    token-only oracle must score 1.0 on every set (shown / unit).
    Reproduction check: when the run's own eval_<tag>.csv is found (`run_log`,
    else the checkpoint's saved --log-dir, else <run dir>/logs; read only) and
    the eval seed and size are the run's, the rescored `answer` rows are
    compared with the run's rows at the checkpoint's step and the outcome is
    printed and stored. On a GPU a run evaluates the COMPILED model and
    --rescore the eager one, so a difference of an example or two on a stratum
    can be numerical; anything larger means the checkpoint is not the one
    behind those rows."""
    t_start = time.time()
    cli = dict(cli or {})
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("task", "toy") != "toy":
        raise SystemExit(f"[rescore] {path}: task {state.get('task')!r}; --rescore is defined for the toy task")
    saved = dict(state["args"])
    defaults = vars(build_parser().parse_args([]))
    a = argparse.Namespace(**{**defaults, **saved})
    if "edge_weights" not in saved:
        a.edge_weights = "hidden"          # v8: weights sampled, never in the tokens
    if is_legacy(a):
        raise SystemExit(f"[rescore] {path} was written by a pre-v8 harness (non-causal workspace). "
                         f"Use --audit for those.")
    ignored = sorted(k for k in cli if k not in RESCORE_OVERRIDES + RESCORE_OWN_FLAGS)
    if ignored:
        print(f"  [rescore] ignored command-line options (the checkpoint's own values are used): {ignored}",
              flush=True)
    for k in RESCORE_OVERRIDES:
        if k in cli:
            setattr(a, k, cli[k])
    arm, seed, step = state["arm"], state.get("seed"), int(state["step"])
    made_by = saved.get("harness_version", "?")

    # ---- the checkpoint's own world sizes fix the vocabulary and the position table
    orig_sizes = sorted({saved["toy_vars"], *saved.get("eval_vars", [])})
    vocab_vars = max(orig_sizes)
    fmt = dict(edge_order=a.edge_order, hide_order=a.hide_order, cot=(arm == "dense_cot"),
               vocab_vars=vocab_vars, cot_layout=getattr(a, "cot_layout", "compact"),
               edge_weights=a.edge_weights)

    def mk(n):
        return SCMWorld(n, a.toy_values, int(round(a.toy_max_edges * (n / a.toy_vars))), **fmt)
    world = mk(a.toy_vars)
    a_build = argparse.Namespace(**{**vars(a), "eval_vars": list(saved.get("eval_vars", []))})
    cfg = build_config(a_build, world, max_seq_len=max(mk(n).seq_len for n in orig_sizes))
    # the run's own sizes are always scored; --eval-vars ADDS worlds
    eval_sizes = sorted({*orig_sizes, *a.eval_vars})
    too_big = [n for n in eval_sizes if n > vocab_vars]
    if too_big:
        raise SystemExit(f"[rescore] --eval-vars {too_big}: the checkpoint's vocabulary has {vocab_vars} variable "
                         f"tokens (it was trained with --toy-vars {saved['toy_vars']} --eval-vars "
                         f"{saved.get('eval_vars', [])}). A larger world needs tokens the model does not have; "
                         f"sizes up to {vocab_vars} can be rescored.")
    worlds = {n: mk(n) for n in eval_sizes}
    assert max(w.seq_len for w in worlds.values()) <= cfg.backbone.max_seq_len

    model, meta = build_model(arm, cfg, a, device)
    model.load_state_dict(state["model"])
    model.eval()
    interv = None
    if state.get("interv") is not None:
        interv = InterventionEncoder(cfg.causal.n_vars, a.toy_values, cfg.causal.d_var).to(device)
        interv.load_state_dict(state["interv"])
        interv.eval()
    meta = {**(state.get("meta") or {}), **meta}
    if arm in LOOPED_ARMS:
        if "eval_loops" not in cli or not a.eval_loops:
            a.eval_loops = list(range(1, a.r + 1))
        if a.r not in a.eval_loops:
            a.eval_loops = sorted({*a.eval_loops, a.r})        # the trained depth is always scored
        if max(a.eval_loops) > a.r and a.loop_embed == "learned":
            raise SystemExit(f"[rescore] --eval-loops {a.eval_loops} exceeds the checkpoint's --r {a.r}: its "
                             f"learned loop-index table has {a.r} rows")
    stem = pathlib.Path(path).stem
    tag = stem[:-len("_latest")] if stem.endswith("_latest") else stem
    out = pathlib.Path(out_dir) if out_dir else pathlib.Path(path).resolve().parent.parent / f"rescore_{HARNESS_VERSION}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"  [rescore] {arm} seed {seed} step {step} (written by harness {made_by}; edge weights "
          f"{a.edge_weights}; trained at N={saved['toy_vars']}, vocabulary for N<={vocab_vars}"
          + (f"; R={a.r}" if arm in LOOPED_ARMS else "") + f") | params {meta['params']:,} | device {device}",
          flush=True)
    print(f"  [rescore] the run's command-line arguments, as saved in the checkpoint: "
          + json.dumps({k: v for k, v in saved.items() if not k.startswith("_")}, default=str, sort_keys=True),
          flush=True)

    pr = causality_probe(model, arm, world, "toy", cfg, a, interv, randomize=False)
    print(f"  [causal] {arm}: max |d logit| at positions <= p after perturbing tokens > p = "
          f"{pr['max_dlogit']:.3e}" + ("  OK" if pr["causal"] else "  NON-CAUSAL"), flush=True)
    if not pr["causal"]:
        raise SystemExit(f"[causal] {path}: the rebuilt model reads later tokens (max |d logit| "
                         f"{pr['max_dlogit']:.3e}); its accuracies are not interpretable. Refusing to rescore.")

    # ---- fixed sets -------------------------------------------------------------
    eval_sets = {n: StratifiedEvalSet(w, n_per=a.eval_per_stratum, seed=a.eval_seed,
                                      max_draws=a.eval_max_draws, oracle_samples=a.oracle_samples)
                 for n, w in worlds.items()}
    mp_sets = {}
    if a.multipath_per_stratum > 0:
        mp_sets[world.N] = MultiPathEvalSet(world, n_per=a.multipath_per_stratum, seed=a.multipath_seed,
                                            oracle_samples=a.oracle_samples)
    sets = [("standard", n, es) for n, es in eval_sets.items()] + \\
           [("multipath", n, es) for n, es in mp_sets.items()]
    for label, n, es in sets:
        same = label == "standard" and n in orig_sizes and a.eval_seed == saved.get("eval_seed") \\
            and a.eval_per_stratum == saved.get("eval_per_stratum")
        print(f"  [set] {label} N={n}: {es.n} ex ({es.draws:,} draws), hop strata "
              f"{ {k: v for k, v in es.counts.items() if v} }, path-count strata "
              f"{ {k: v for k, v in es.pcounts.items() if v} }"
              + ("  [the run's own fixed set]" if same else ""), flush=True)
        print(f"        oracle " + "  ".join(f"{nm} {es.oracle_ceiling[nm]:.3f}" for nm in es.names if es.counts[nm])
              + " | single shift " + "  ".join(f"{nm} {es.single_shift[nm]:.3f}" for nm in es.names if es.counts[nm])
              + " | copy " + "  ".join(f"{nm} {es.copy_baseline[nm]:.3f}" for nm in es.names if es.counts[nm]),
              flush=True)
        if a.edge_weights != "hidden" and es.oracle_ceiling_all < 1.0:
            raise SystemExit(f"[identifiability] {label} N={n}: the token-only oracle scores "
                             f"{es.oracle_ceiling_all:.4f} < 1.0; refusing to rescore.")
        if a.edge_weights != "hidden" and not bool((es.path["exact"] == es.data["answer"]).all()):
            raise SystemExit(f"[rescore] {label} N={n}: z_y + S * delta does not reproduce every answer; the "
                             f"path statistics would be wrong.")

    # ---- eval rows + per-example predictions ----------------------------------
    collect: dict = {}
    rows = run_stratified_eval(model, eval_sets, a.toy_vars, arm, cfg, a, interv, device, step - 1, seed,
                               meta, mp_sets=mp_sets, collect=collect)
    main_loops = a.r if arm in LOOPED_ARMS else None
    print_eval_summary(rows, eval_sets, a.toy_vars, a.r if arm in LOOPED_ARMS else None)
    eval_path = out / f"eval_{tag}.csv"
    if eval_path.exists():
        eval_path.unlink()                 # a rescore file is rewritten, never appended to
    lg = EvalLogger(eval_path)
    lg.log(rows)
    lg.close()

    run_check = {"status": "not run"}
    own_sets = a.eval_seed == saved.get("eval_seed") and a.eval_per_stratum == saved.get("eval_per_stratum") \\
        and a.eval_max_draws == saved.get("eval_max_draws", a.eval_max_draws)
    cands = [pathlib.Path(run_log)] if run_log else \\
        [pathlib.Path(str(saved.get("log_dir", ""))) / f"eval_{tag}.csv",
         pathlib.Path(path).resolve().parent.parent / "logs" / f"eval_{tag}.csv",
         pathlib.Path(path).resolve().parent.parent / pathlib.Path(str(saved.get("log_dir", "logs"))).name / f"eval_{tag}.csv"]
    found = next((c for c in cands if c.is_file()), None)
    if not own_sets:
        run_check = {"status": "skipped: --eval-seed / --eval-per-stratum / --eval-max-draws differ from the run's, "
                               "so the fixed sets are not the run's"}
    elif found is None:
        run_check = {"status": "skipped: the run's eval CSV was not found", "looked_in": [str(c) for c in cands]}
    else:
        run_check = {"status": "compared", **_run_eval_check(rows, found, step - 1)}
    if run_check["status"] == "compared":
        n_d = len(run_check["differences"])
        print(f"  [check] the run's own eval at step {step - 1} ({run_check['run_log']}): "
              f"{run_check['rows_identical']} of {run_check['rows_compared']} `answer` rows reproduced"
              + ("" if run_check["rows_compared"] else "  (the run log has no eval at this step: the checkpoint "
                                                       "was not written at an eval step)")
              + (f"; DIFFERENCES: {run_check['differences'][:6]}" if n_d else ""), flush=True)
    else:
        print(f"  [check] reproduction of the run's own eval: {run_check['status']}"
              + (f" (looked in {run_check['looked_in']}; pass --rescore-run-log)" if "looked_in" in run_check else ""),
              flush=True)

    readout_ok = arm in CLEAN_LOOP_ARMS and not world.cot
    untrained = None
    if readout_ok and not a.no_untrained_control:
        st_rng = rng_state()
        seed_everything(int(seed or 0) + 104_729)
        untrained, _ = build_model(arm, cfg, a, device)
        untrained.eval()
        load_rng_state(st_rng)
    ckpt_name = os.path.basename(path)
    ex_rows, cell_rows, pass_rows, checks = [], [], [], {}
    for label, n, es in sets:
        w = es.world
        base = {"ckpt": ckpt_name, "arm": arm, "seed": seed, "step": step, "set": label, "eval_vars": n}
        pred = collect[(label, n, main_loops)]
        cell_rows += _cell_rows(base, es, pred)
        rd = rd0 = None
        if readout_ok:
            rd = pass_readouts(model, es, arm, cfg, a, device, interv)
            pass_rows += _pass_rows({**base, "model": "checkpoint"}, es, rd)
            checks[f"{label}_N{n}"] = {
                "last_pass_dlogit": rd["last_pass_dlogit"],
                "last_pass_value_token_share": float(rd["is_value"][-1].float().mean()),
                "last_pass_equals_model_answer": float((rd["answers"][-1] == pred).float().mean()),
                "model_answer_matches_eval": bool((rd["final"] == pred).all())}
            if untrained is not None:
                rd0 = pass_readouts(untrained, es, arm, cfg, a, device, None)
                pass_rows += _pass_rows({**base, "model": "untrained"}, es, rd0)
        P, pth = es.path["P"], es.path
        for i in range(es.n):
            r = {**base, "idx": i, "hop": int(pth["hop"][i]), "hop_stratum": es.names[int(es.strat[i])],
                 "P": int(P[i]), "P_stratum": es.pnames[int(es.pstrat[i])], "L": int(pth["L"][i]),
                 "delta": int(pth["delta"][i]), "x": int(pth["x"][i]), "y": int(pth["y"][i]),
                 "v": int(pth["v"][i]), "z_x": int(pth["z_x"][i]), "n_edges": int(pth["n_edges"][i]),
                 "answer": int(es.data["answer"][i]), "copy_answer": int(pth["copy"][i]),
                 "single_shift_answer": int(pth["single"][i])}
            for k in range(PATH_K_MAX):
                r[f"paths_le_{k + 1}_answer"] = int(pth["trunc"][i, k])
            m = int(pred[i])
            r.update({"model_answer": m, "correct": int(m == r["answer"]),
                      "model_eq_single_shift": int(m == r["single_shift_answer"]),
                      "model_eq_copy": int(m == r["copy_answer"])})
            if arm in LOOPED_ARMS:
                for nl in a.eval_loops:
                    r[f"model_answer_loops{nl}"] = int(collect[(label, n, nl)][i])
            if rd is not None:
                for q in range(rd["answers"].shape[0]):
                    r[f"readout_pass{q + 1}"] = int(rd["answers"][q, i])
            if rd0 is not None:
                r["untrained_readout_last_pass"] = int(rd0["answers"][-1, i])
            ex_rows.append(r)
    _write_csv(out / f"examples_{tag}.csv", ex_rows)
    _write_csv(out / f"cells_{tag}.csv", cell_rows)
    if pass_rows:
        _write_csv(out / f"passes_{tag}.csv", pass_rows)
        for label, n, es in sets:
            sel = [r for r in pass_rows if r["set"] == label and r["eval_vars"] == n and r["stratum"] == "all"]
            for mdl in ("checkpoint", "untrained"):
                for tname in ("answer", "single_shift", "copy"):
                    line = [r for r in sel if r["model"] == mdl and r["target"] == tname]
                    if line:
                        print(f"      [readout] {label} N={n} {mdl:<10s} agreement with {tname:<12s} after pass "
                              + "  ".join(f"{r['pass']}: {r['agree']:.3f}" for r in line), flush=True)
        for k, v in checks.items():
            print(f"      [readout] {k}: last-pass readout logits - model logits {v['last_pass_dlogit']:.1e} "
                  f"(bound {READOUT_ROUNDING_BOUND:g}); the model's top token is a value token on "
                  f"{v['last_pass_value_token_share']:.3f} of examples; last-pass readout = model answer on "
                  f"{v['last_pass_equals_model_answer']:.3f}", flush=True)
        bad = {k: v for k, v in checks.items()
               if v["last_pass_dlogit"] > READOUT_ROUNDING_BOUND or not v["model_answer_matches_eval"]}
        if bad:
            raise SystemExit(f"[rescore] per-pass readout control failed (the last pass must be the model): {bad}")
    elif arm in LOOPED_ARMS:
        print(f"  [readout] per-pass readout is implemented for {CLEAN_LOOP_ARMS} without chain-of-thought; "
              f"{arm} is scored at --eval-loops {a.eval_loops} only", flush=True)
    rp = write_report(out, "toy")
    summary = {"checkpoint": str(path), "tag": tag, "arm": arm, "seed": seed, "step": step,
               "written_by_harness": made_by, "rescored_by_harness": HARNESS_VERSION,
               "edge_weights": a.edge_weights, "train_vars": saved["toy_vars"], "vocab_vars": vocab_vars,
               "eval_sizes": eval_sizes, "eval_loops": a.eval_loops if arm in LOOPED_ARMS else None,
               "params": meta["params"], "causal_probe_dlogit": pr["max_dlogit"],
               "sets": {f"{label}_N{n}": {"n": es.n, "draws": es.draws, "hop_counts": es.counts,
                                          "p_counts": es.pcounts, "oracle_ceiling_all": es.oracle_ceiling_all,
                                          "single_shift": es.single_shift, "copy_baseline": es.copy_baseline}
                        for label, n, es in sets},
               "readout_checks": checks, "untrained_control": untrained is not None,
               "run_eval_check": run_check,
               "overrides_from_command_line": {k: cli[k] for k in RESCORE_OVERRIDES if k in cli},
               "ignored_command_line_options": ignored, "saved_args": saved,
               "files": sorted(p_.name for p_ in out.iterdir() if tag in p_.name) + ([rp.name] if rp else []),
               "wall_s": round(time.time() - t_start, 1)}
    (out / f"rescore_{tag}.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"  [rescore] wrote {out}: eval_{tag}.csv ({len(rows)} rows), examples_{tag}.csv ({len(ex_rows)} rows), "
          f"cells_{tag}.csv ({len(cell_rows)} rows)"
          + (f", passes_{tag}.csv ({len(pass_rows)} rows)" if pass_rows else "")
          + f", rescore_{tag}.json" + (f", {rp.name}" if rp else "") + f"  [{summary['wall_s']} s]", flush=True)
    return summary


def write_report(log_dir, task: str = "toy") -> Optional[pathlib.Path]:
''')

# ---- E14: docs ------------------------------------------------------------------------------------------
sub('''                   help="loop counts at which looped arms are scored in eval_<tag>.csv (column "
                        "n_loops); default = --r only. Values above --r need --loop-embed sinusoidal")
''', '''                   help="loop counts at which looped arms are scored in eval_<tag>.csv (column "
                        "n_loops); default = --r only (--rescore: 1..R). Values above --r need "
                        "--loop-embed sinusoidal. For looped_clean a run of r < R passes scales the "
                        "branch by 1/r; the state after pass r of the R-pass run is --rescore's readout")
''')

out = t.replace("\n", "\r\n").encode("utf-8")
open(DST, "wb").write(out)
print(f"{n_edits} edits applied; {DST}: {len(out)} bytes, {t.count(chr(10))} lines, sha256 {hashlib.sha256(out).hexdigest()}")
