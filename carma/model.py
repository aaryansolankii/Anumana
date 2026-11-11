"""CARMA: the assembled architecture.

Depth layout follows the prelude / recurrent-core / coda factorisation:

    tokens -> embed -> PRELUDE  (fixed depth, builds the representation)
                        |
                        v
             +---> CORE (looped r = 1..R, weight-shared) ---+
             |       |                                      |
             |       +-> global workspace (slot bottleneck) |
             |       +-> causal engine (SCM over slots)     |
             |       +-> episodic memory read               |
             |       +-> metacognitive halting              |
             +----------------------------------------------+
                        |
                        v
                     CODA -> logits
                     world model (latent rollout from the final state)

Everything inside the loop shares weights, so the compute spent on a problem
is decoupled from the parameter count. That is the point: "think longer"
should not mean "be a bigger model".

The model is INSTANTIATED but NEVER TRAINED. All weights are at their
initialisation. Any output it produces is noise, and the only claims made for
it are structural.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CarmaConfig
from .primitives import (RMSNorm, RotaryCache, TransformerBlock, build_stack,
                         causal_mask)
from .workspace import GlobalWorkspace
from .causal import CausalEngine, acyclicity
from .memory import EpisodicMemory
from .world_model import LatentWorldModel
from .metacog import (MetacognitiveController, halting_distribution,
                      kl_to_geometric, expected_depth, ROUTES)


def _nig_nll(mu, nu, alpha, beta, y):
    """Negative log-likelihood of a Normal-Inverse-Gamma evidential head
    (Amini et al.), used here to make the model predict its own error."""
    om = 2.0 * beta * (1.0 + nu)
    return (0.5 * torch.log(torch.pi / nu)
            - alpha * torch.log(om)
            + (alpha + 0.5) * torch.log(nu * (y - mu) ** 2 + om)
            + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))


class SinusoidalLoopEmbedding(nn.Module):
    """Fixed sin/cos code of the loop index with a single learned gain.

    Defined for every non-negative index, so a model trained at R loops can be
    run at 2R or 3R; a learned table cannot. `scale` matches the per-channel
    magnitude of the learned alternative at init (init_embed_std).
    """

    def __init__(self, d_model: int, scale: float = 0.02, base: float = 10_000.0):
        super().__init__()
        half = d_model // 2
        inv_freq = base ** (-torch.arange(0, half, dtype=torch.float32) / max(1, half))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.odd = d_model % 2
        self.scale = scale
        self.gain = nn.Parameter(torch.ones(()))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        ang = idx.to(torch.float32)[:, None] * self.inv_freq[None, :]
        code = torch.cat([ang.sin(), ang.cos()], dim=-1)
        if self.odd:
            code = torch.nn.functional.pad(code, (0, 1))
        return (self.scale * self.gain) * code.to(self.gain.dtype)


def _slice_last_position(cz: dict, B: int, Tc: int) -> dict:
    """Engine outputs computed over a (B*Tc)-flattened batch, reduced to the
    LAST position (B, ...), which is what the loss terms consume."""
    out = {}
    for k, v in cz.items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B * Tc:
            out[k] = v.reshape(B, Tc, *v.shape[1:])[:, -1]
        else:
            out[k] = v
    return out


class CarmaModel(nn.Module):
    def __init__(self, cfg: CarmaConfig, init: bool = True,
                 allow_noncausal_legacy: bool = False):
        super().__init__()
        self.cfg = cfg
        bb = cfg.backbone
        D = bb.d_model

        self.embed = nn.Embedding(bb.vocab_size, D)
        self.rope = RotaryCache(bb.d_head, bb.max_seq_len, bb.rope_theta)

        self.prelude = build_stack(bb, bb.n_prelude_layers, moe_offset=0)
        self.core = build_stack(bb, bb.n_core_layers, moe_offset=bb.n_prelude_layers)
        self.coda = build_stack(bb, bb.n_coda_layers,
                                moe_offset=bb.n_prelude_layers + bb.n_core_layers)

        self.inject_norm = RMSNorm(D, bb.norm_eps)
        self.inject = nn.Linear(2 * D, D, bias=False)

        rc = cfg.reasoning
        # tells the weight-tied block which iteration it is on
        if not rc.loop_index_embedding:
            self.loop_embed = None
        elif rc.loop_index_embedding_kind == "sinusoidal":
            self.loop_embed = SinusoidalLoopEmbedding(D, scale=bb.init_embed_std)
        elif rc.loop_index_embedding_kind == "learned":
            self.loop_embed = nn.Embedding(rc.r_max, D)
        else:
            raise ValueError(f"loop_index_embedding_kind={rc.loop_index_embedding_kind!r}")
        # a learned table has r_max rows; only without one can the loop be run
        # deeper than it was built (the 2R / 3R extrapolation evaluations)
        self.loop_extrapolable = not isinstance(self.loop_embed, nn.Embedding)
        self.loop_scale = nn.Parameter(torch.ones(rc.r_max))
        # per-channel gate bounding how much of each loop's update is accepted
        self.loop_gate = (nn.Parameter(torch.zeros(D)) if rc.loop_update_gate else None)

        self.workspace = GlobalWorkspace(D, cfg.workspace, bb.norm_eps,
                                         stochastic_slots=rc.state_init_std > 0,
                                         decoder=True,
                                         allow_noncausal_legacy=allow_noncausal_legacy)
        self.causal = CausalEngine(D, cfg.causal, bb.norm_eps) if cfg.causal.enabled else None
        self.causal_to_slots = (
            nn.Parameter(torch.randn(cfg.causal.n_vars, cfg.workspace.n_slots)
                         * (cfg.causal.n_vars ** -0.5))
            if cfg.causal.enabled else None)
        self.memory = EpisodicMemory(D, cfg.memory, bb.norm_eps) if cfg.memory.enabled else None
        self.world_model = (LatentWorldModel(D, cfg.world_model, bb.norm_eps)
                            if cfg.world_model.enabled else None)
        self.metacog = MetacognitiveController(D, cfg.metacog, bb.norm_eps,
                                               halt_bias_init=cfg.reasoning.halt_bias_init)

        self.final_norm = RMSNorm(D, bb.norm_eps)
        self.lm_head = nn.Linear(D, bb.vocab_size, bias=False)
        if bb.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        if init:
            self._init_parameters()

    # ------------------------------------------------------------------ init
    def _init_parameters(self) -> None:
        """Initialise weights, leaving deliberately-set biases alone.

        Two schemes. `fan_in` gives every Linear unit gain and then damps the
        residual output projections by 1/sqrt(2 * n_residual_blocks) so the
        residual stream variance does not grow with depth. `flat_0.02` is the
        constant-std convention; it is retained only because it demonstrably
        destroys multi-hop signal propagation through the causal mechanisms,
        which the verification suite measures.
        """
        bb = self.cfg.backbone
        scheme = bb.init_scheme
        n_res = bb.init_n_res or max(1, bb.n_prelude_layers + bb.n_core_layers + bb.n_coda_layers)
        res_scale = (2.0 * n_res) ** -0.5
        self.init_n_res, self.res_scale = int(n_res), float(res_scale)

        residual_out = set()
        for mod in self.modules():
            if hasattr(mod, "wo"):
                residual_out.add(id(mod.wo.weight))
            if hasattr(mod, "w2"):
                residual_out.add(id(mod.w2.weight))
            if hasattr(mod, "out_proj") and isinstance(getattr(mod, "out_proj"), nn.Linear):
                residual_out.add(id(mod.out_proj.weight))

        preset_bias = {id(self.metacog.halt_head.bias)}
        if self.memory is not None:
            preset_bias.add(id(self.memory.write_gate.bias))

        for mod in self.modules():
            if isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, std=bb.init_embed_std)
            elif isinstance(mod, nn.Linear):
                if scheme == "flat_0.02":
                    std = 0.02
                else:
                    std = mod.in_features ** -0.5
                if id(mod.weight) in residual_out:
                    std = std * res_scale
                nn.init.normal_(mod.weight, std=std)
                if id(mod.weight) in residual_out and getattr(bb, "init_out", "scaled") == "zero":
                    nn.init.zeros_(mod.weight)
                if mod.bias is not None and id(mod.bias) not in preset_bias:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.GRUCell):
                for name, p in mod.named_parameters():
                    if "weight" in name:
                        nn.init.normal_(p, std=mod.hidden_size ** -0.5)
                    else:
                        nn.init.zeros_(p)
        # the EMA target must start as an exact copy of the online encoder
        if self.world_model is not None:
            self.world_model.target_encoder.load_state_dict(
                self.world_model.encoder.state_dict())
            for p in self.world_model.target_encoder.parameters():
                p.requires_grad_(False)

    # -------------------------------------------------------------- plumbing
    def _run_stack(self, stack: nn.ModuleList, x, cos, sin, mask):
        moe_stats = []
        for blk in stack:
            x, st, _ = blk(x, cos, sin, mask)
            if st is not None:
                moe_stats.append(st)
        return x, moe_stats

    # --------------------------------------------------------------- forward
    def forward(
        self,
        input_ids: torch.Tensor,
        n_steps: Optional[int] = None,
        collect_step_logits: bool = False,
        step_logit_positions: Optional[torch.Tensor] = None,   # (B, n_sub) int64
        adaptive: bool = False,
        commit_memory: bool = False,
        do_mask: Optional[torch.Tensor] = None,
        do_values: Optional[torch.Tensor] = None,
        a_given: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        causal_from: Optional[int] = None,
    ) -> dict:
        """`causal_from` (v8): first position at which the causal engine's side
        inputs (a_given, do_mask, do_values) are fully determined by the tokens
        at or before it. The engine runs on the per-position slot states of
        positions >= causal_from only, so no earlier position can receive
        information parsed from later tokens. None = 0 (no side inputs, or the
        caller accepts that they are sequence-global)."""
        bb, rc = self.cfg.backbone, self.cfg.reasoning
        B, T = input_ids.shape
        R = n_steps if n_steps is not None else rc.r_max
        R = max(rc.r_min, R if self.loop_extrapolable else min(R, rc.r_max))

        x = self.embed(input_ids)
        cos, sin = self.rope.get(T)
        mask = causal_mask(T, x.device, x.dtype)

        e, moe_stats = self._run_stack(self.prelude, x, cos, sin, mask)

        # latent state initialised deterministically from the prelude by
        # default; state_init_std > 0 selects the stochastic ablation arm
        s = e
        if rc.state_init_std > 0:
            s = s + rc.state_init_std * torch.randn(
                e.shape, device=e.device, dtype=e.dtype, generator=generator)
        slots0 = self.workspace.init_slots(B, e.device, e.dtype, generator,
                                           stochastic=rc.state_init_std > 0)
        slots = slots0
        per_pos_halt = getattr(rc, "halt_per_position", False)

        lambdas: List[torch.Tensor] = []
        step_logits: List[torch.Tensor] = []
        trace = []
        cum_halt = None
        n_executed = 0

        for r in range(R):
            n_executed = r + 1
            s_prev = s
            if rc.inject_prelude_each_step:
                s = s + self.inject(torch.cat([self.inject_norm(s), e], dim=-1))
            if self.loop_embed is not None:
                s = s + self.loop_embed(torch.full((1,), r, device=s.device, dtype=torch.long))
            # past r_max (extrapolation only) the last learned per-loop scale is reused
            r_par = min(r, rc.r_max - 1)

            # detach outside the truncated-BPTT window
            if self.training and (R - r) > rc.truncated_bptt_steps:
                s = s.detach()

            s_in = s
            s, st = self._run_stack(self.core, s, cos, sin, mask)
            moe_stats += st
            upd = (s - s_in) * self.loop_scale[r_par]
            if self.loop_gate is not None:
                upd = upd * torch.sigmoid(self.loop_gate)
            s = s_in + upd

            # per-position slot state (B, T, S, D) in causal mode; queries come
            # from the position-independent initial slots on every visit
            s, slots, wattn = self.workspace(s, slots, query_slots=slots0)

            if self.causal is not None and slots.dim() == 4:
                c0 = int(causal_from or 0)
                Tc = T - c0
                S_, D_ = slots.shape[2], slots.shape[3]

                def _rep(x):
                    if x is None:
                        return None
                    return x[:, None].expand(B, Tc, *x.shape[1:]).reshape(B * Tc, *x.shape[1:])
                cz_all = self.causal(slots[:, c0:].reshape(B * Tc, S_, D_),
                                     do_mask=_rep(do_mask), do_values=_rep(do_values),
                                     mode="soft", a_given=_rep(a_given))
                add = torch.einsum("bnd,ns->bsd", cz_all["readout"],
                                   self.causal_to_slots).reshape(B, Tc, S_, D_)
                slots = torch.cat([slots[:, :c0], slots[:, c0:] + add], dim=1)
                cz = _slice_last_position(cz_all, B, Tc)
            elif self.causal is not None:
                cz = self.causal(slots, do_mask=do_mask, do_values=do_values,
                                 mode="soft", a_given=a_given)
                slots = slots + torch.einsum("bnd,ns->bsd", cz["readout"], self.causal_to_slots)
            else:
                cz = None
            s = s + self.workspace.broadcast(s, slots)

            if self.memory is not None:
                surprise = (s - s_prev).pow(2).mean(-1).sqrt()
                m, mstats = self.memory(s, surprise=surprise, commit=commit_memory)
                s = s + m
            else:
                mstats = None

            # v8: per-position halting (B, T); <= v7: mean-pooled over T (B,)
            lam = self.metacog.step_halt_tokens(s) if per_pos_halt else self.metacog.step_halt(s)
            lambdas.append(lam)
            if cum_halt is None:
                cum_halt = torch.zeros_like(lam)

            if collect_step_logits:
                h, _ = self._run_stack(self.coda, s, cos, sin, mask)
                hn = self.final_norm(h)
                if step_logit_positions is not None:
                    # PonderNet needs a prediction per DEPTH, which means running
                    # the LM head R times. At 8k vocab that is the dominant cost
                    # and the dominant activation, so the per-depth loss is taken
                    # on a position subsample: gather first, project second.
                    idx = step_logit_positions[..., None].expand(-1, -1, hn.shape[-1])
                    hn = torch.gather(hn, 1, idx)
                step_logits.append(self.lm_head(hn))

            trace.append({
                "step": r,
                "halt_lambda": lam.detach(),
                "state_delta": float((s - s_prev).detach().pow(2).mean().sqrt()),
                "h_acyclicity": None if cz is None else cz["h_acyclicity"].detach(),
                "workspace": GlobalWorkspace.competition_stats(wattn),
                "memory": mstats,
            })

            cum_halt = cum_halt + lam.detach() * (1 - cum_halt)
            if adaptive and not self.training and r + 1 >= rc.r_min:
                if rc.exit_rule == "learned_gate":
                    stop = bool((cum_halt > rc.halt_threshold).all())
                else:   # post-hoc confidence readout on the current state
                    with torch.no_grad():
                        ep = self.metacog.evidential(s)["epistemic"]
                    stop = bool((ep < rc.confidence_exit_threshold).all())
                if stop:
                    break

        lam_stack = torch.stack(lambdas, dim=-1)                # (B, r) or (B, T, r)
        Rx = lam_stack.shape[-1]
        p_halt = halting_distribution(lam_stack.reshape(-1, Rx)).view(lam_stack.shape)
        e_depth = expected_depth(p_halt.reshape(-1, Rx)).view(lam_stack.shape[:-1])

        h, st = self._run_stack(self.coda, s, cos, sin, mask)
        moe_stats += st
        logits = self.lm_head(self.final_norm(h))

        out = {
            "logits": logits,
            "hidden": h,
            "slots": slots,
            "halt_lambda": lam_stack,
            "p_halt": p_halt,
            "expected_depth": e_depth,
            "n_steps_executed": n_executed,
            "causal": cz,
            "moe_stats": moe_stats,
            "trace": trace,
            "metacog": self.metacog(h),
        }
        if collect_step_logits:
            out["step_logits"] = step_logits
            out["step_logit_positions"] = step_logit_positions
        if self.world_model is not None:
            # the workspace contents ARE the action/plan the rollout is
            # conditioned on -- this is what makes a constant prediction wrong
            out["world_model"] = self.world_model(h, actions=GlobalWorkspace.last(slots))
        return out

    # ---------------------------------------------------- explicit CF query
    def counterfactual_query(
        self,
        input_ids: torch.Tensor,
        do_mask: torch.Tensor,
        do_values: torch.Tensor,
        n_steps: int = 1,
        tau: float = 0.5,
        top_k: Optional[int] = None,
        a_given: Optional[torch.Tensor] = None,
    ) -> dict:
        """Run the causal engine in EXACT (hard-DAG) mode on the workspace that
        the backbone produces. This is the mode with the formal guarantees.

        Supply `a_given` for any query whose answer is meant to be believed;
        without it the engine reasons over whatever its structure head
        proposed, which is a hypothesis and not a causal graph."""
        if self.causal is None:
            raise RuntimeError(
                "counterfactual_query requires the causal engine; this model was "
                "built with causal.enabled=False (the ablated arm).")
        bb = self.cfg.backbone
        B, T = input_ids.shape
        x = self.embed(input_ids)
        cos, sin = self.rope.get(T)
        mask = causal_mask(T, x.device, x.dtype)
        e, _ = self._run_stack(self.prelude, x, cos, sin, mask)
        s = e
        slots0 = self.workspace.init_slots(B, e.device, e.dtype)
        slots = slots0
        for _ in range(n_steps):
            s, _ = self._run_stack(self.core, s, cos, sin, mask)
            s, slots, _ = self.workspace(s, slots, query_slots=slots0)
        slots = GlobalWorkspace.last(slots)       # the query is about the whole sequence
        kw = dict(mode="hard", tau=tau, top_k=top_k, a_given=a_given)
        factual = self.causal.counterfactual(slots, None, None, **kw)
        cf = self.causal.counterfactual(slots, do_mask, do_values, **kw)
        return {"slots": slots, "factual": factual, "counterfactual": cf}

    # ----------------------------------------------------------------- loss
    def loss(self, out: dict, targets: torch.Tensor,
             effect_targets: Optional[torch.Tensor] = None,
             a_given: Optional[torch.Tensor] = None,
             verifier_labels: Optional[torch.Tensor] = None,
             lm_override: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
             exclude_terms: Tuple[str, ...] = ()) -> dict:
        """The objective that WOULD be optimised.

        Never used for training here. It exists so the verification suite can
        confirm that every term is differentiable and that the union of terms
        reaches every trainable parameter -- an objective that leaves part of
        the network unreachable is a design defect, not a detail.

        `effect_targets` carries interventional supervision when it exists.
        When it is None the interventional terms are structurally absent
        rather than silently zero, because no amount of observational data
        produces them.
        """
        lc = self.cfg.loss
        B = targets.shape[0]
        terms = {}

        p_halt = out["p_halt"]
        if lm_override is not None:
            # (scalar, per-example) computed by the caller -- e.g. train.py's
            # answer-only toy supervision -- replaces the next-token LM term
            terms["lm"], per_example = lm_override
        elif "step_logits" in out:
            # PonderNet: expectation of the per-depth loss under p(halt)
            pos = out.get("step_logit_positions")
            if pos is None:
                sliced = [(lg[:, :-1], targets[:, 1:]) for lg in out["step_logits"]]
            else:
                # logits were gathered at `pos`, so the target of position p is
                # token p+1. train.py guarantees pos <= T-2.
                tgt = torch.gather(targets, 1, pos + 1)
                sliced = [(lg, tgt) for lg in out["step_logits"]]
            per = torch.stack([
                F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1),
                                reduction="none").view(B, -1)
                for lg, tg in sliced
            ], dim=-1)                                            # (B, n, R)
            if p_halt.dim() == 3:
                # v8 per-position halting: weight each position's per-depth
                # loss by THAT position's depth distribution
                Rx = p_halt.shape[-1]
                pp = (p_halt[:, :-1] if pos is None else
                      torch.gather(p_halt, 1, pos[..., None].expand(-1, -1, Rx)))
                weighted = (pp * per).sum(-1)                     # (B, n)
                terms["lm"] = weighted.mean()
                per_example = weighted.mean(-1)
            else:
                per = per.mean(1)                                 # (B, R), <= v7
                terms["lm"] = (p_halt * per).sum(-1).mean()
                per_example = (p_halt * per).sum(-1)
        else:
            lg = out["logits"]
            ce = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]),
                                 targets[:, 1:].reshape(-1), reduction="none").view(B, -1)
            terms["lm"] = ce.mean()
            per_example = ce.mean(-1)

        terms["halt_kl"] = kl_to_geometric(p_halt.reshape(-1, p_halt.shape[-1]),
                                           self.cfg.reasoning.halt_prior_lambda).mean()

        # ---- causal ------------------------------------------------------
        # In the causal-engine-ablated arm every term below is ABSENT from the
        # returned dict, not set to zero. Zeroing would make the ablated arm's
        # total silently comparable to the grounded arm's; absence makes the
        # difference legible in the CSV.
        cz = out["causal"]
        if cz is not None:
            # both priors act on the PROPOSAL; a supplied graph needs neither
            terms["acyclicity"] = cz["h_acyclicity"].mean()
            terms["adj_l1"] = cz["A_induced"].abs().mean()
            # self-distillation: the scalar head must agree with the engine's own
            # computed counterfactual displacement. This trains the readout, NOT
            # the causal content -- that needs interventional data.
            with torch.no_grad():
                dmag = cz["delta"].pow(2).mean(-1).sqrt()
            terms["effect_distill"] = F.mse_loss(cz["effect"], dmag)

            if effect_targets is not None:
                terms["effect_supervised"] = F.mse_loss(cz["effect"], effect_targets)
                terms["intervention_consistency"] = cz["delta"].pow(2).mean()

        # ---- world model -------------------------------------------------
        if "world_model" in out:
            wm = out["world_model"]
            terms["world_model"] = self.world_model.prediction_loss(wm["z_pred"], out["hidden"])
            vt = self.world_model.vicreg_terms(wm["z"])
            terms["variance_covariance"] = vt["variance_penalty"] + 0.04 * vt["covariance_penalty"]
            # ground the rollout in observables: predict future tokens from it
            ptm = wm["pred_to_model"]                      # (B, H, D)
            H = min(ptm.shape[1], targets.shape[1] - 1)
            if H > 0:
                tok_logits = self.lm_head(self.final_norm(ptm[:, :H]))
                terms["world_model_tokens"] = F.cross_entropy(
                    tok_logits.reshape(-1, tok_logits.shape[-1]),
                    targets[:, 1:1 + H].reshape(-1))

        # ---- structure proposal -------------------------------------------
        # The structure head is trained as SUPERVISED structure prediction
        # against a supplied graph, never as unsupervised discovery.
        if a_given is not None and cz is not None and "A_induced" in cz:
            # F.binary_cross_entropy is refused inside a bf16/fp16 autocast
            # region ("unsafe to autocast"); compute this term in fp32 with
            # autocast disabled, then it joins the total like any other term
            a_ind = cz["A_induced"]
            with torch.autocast(device_type=a_ind.device.type, enabled=False):
                terms["structure_proposal"] = F.binary_cross_entropy(
                    a_ind.float().clamp(1e-6, 1 - 1e-6), (a_given > 0).float())

        # ---- metacognition -----------------------------------------------
        # NOT self-critique. Intrinsic self-correction without external
        # feedback does not improve reasoning and often degrades it
        # (arXiv:2310.01798, arXiv:2311.08516), and the failure is in error
        # FINDING. What is trained here is a compatibility function on
        # (context, candidate) with in-batch negatives -- a contrastive
        # objective with constructed negatives, which is a different claim.
        h = out["hidden"]
        pos = self.metacog.score(h, h)
        neg = self.metacog.score(h, torch.roll(h, 1, dims=0))
        terms["verifier_contrastive"] = F.softplus(pos - neg + 1.0).mean()
        if verifier_labels is not None:
            terms["verifier_supervised"] = F.binary_cross_entropy_with_logits(
                -pos, verifier_labels.to(pos.dtype))

        terms["calibration"] = out["metacog"]["calibration_logits"].pow(2).mean()

        # ---- router stability ---------------------------------------------
        zl = [s["z_loss"] for s in out.get("moe_stats", []) if "z_loss" in s]
        if zl:
            terms["router_z"] = torch.stack(zl).mean()

        mc = out["metacog"]
        if "mu" in mc:
            # evidential NLL against the model's OWN realised loss: the target
            # is available at every training step, which is what makes
            # error-prediction a self-supervised metacognitive signal
            terms["metacog_nll"] = _nig_nll(mc["mu"], mc["nu"], mc["alpha"], mc["beta"],
                                            per_example.detach()).mean()

        lp = mc["route_logprobs"]
        cost = torch.tensor([1.0, float(self.cfg.reasoning.r_max), 1.5, 2.0],
                            device=lp.device, dtype=lp.dtype)[: lp.shape[-1]]
        cost = cost / cost.max()
        terms["route"] = (lp.exp() * cost[None]).sum(-1).mean()
        terms["route_entropy"] = (lp.exp() * lp).sum(-1).mean()   # negative entropy

        for k in exclude_terms:
            terms.pop(k, None)
        total = sum(getattr(lc, k, 0.0) * v for k, v in terms.items())
        terms["total"] = total
        return terms

    # ------------------------------------------------------------- utilities
    def param_report(self) -> dict:
        groups = {
            "embedding": ["embed"],
            "prelude": ["prelude"],
            "recurrent_core": ["core"],
            "coda": ["coda"],
            "state_injection": ["inject"],
            "workspace": ["workspace"],
            "causal_engine": ["causal", "causal_to_slots"],
            "episodic_memory": ["memory"],
            "world_model": ["world_model"],
            "metacognition": ["metacog"],
            "lm_head": ["lm_head"],
            "final_norm": ["final_norm"],
        }
        tied = self.cfg.backbone.tie_embeddings
        seen, rep = set(), {}
        for g, prefixes in groups.items():
            n = 0
            for name, p in self.named_parameters():
                if any(name.startswith(pre) for pre in prefixes):
                    if id(p) in seen:
                        continue
                    seen.add(id(p))
                    n += p.numel()
            rep[g] = n
        rep["TOTAL_unique"] = sum(p.numel() for p in
                                  {id(p): p for p in self.parameters()}.values())
        rep["tied_embeddings"] = tied
        return rep
