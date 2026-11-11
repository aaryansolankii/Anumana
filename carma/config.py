"""Configuration objects for CARMA.

CARMA = Causal-Abductive Recurrent Metacognitive Architecture.

Everything is a plain dataclass so a config round-trips through JSON and so the
analytic parameter counter in `carma.budget` can read a config that was never
instantiated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, fields
from typing import Optional


@dataclass
class BackboneConfig:
    """Dense / MoE transformer trunk."""

    vocab_size: int = 32_000
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2          # grouped-query attention; must divide n_heads
    d_head: Optional[int] = None  # defaults to d_model // n_heads
    ffn_mult: float = 8 / 3       # SwiGLU keeps params ~ 2/3 of a 4x GELU MLP
    ffn_multiple_of: int = 64     # round hidden dim up to this
    rope_theta: float = 500_000.0
    max_seq_len: int = 4096
    qk_norm: bool = True          # RMSNorm on q and k before the dot product
    attention_sink: bool = True   # allocate the key-bias slot deliberately
    # "explicit" writes the matmul/softmax out so the verification suite can see
    # every tensor; "sdpa" dispatches to the fused kernel for training speed.
    # The two are checked against each other to 1e-5 in the invariant suite.
    # NOTE: with attention_sink=True the sink column has to be supplied through
    # an additive mask, so the is_causal flash fast path is unavailable; set
    # attention_sink=False to get it.
    attn_impl: str = "explicit"
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True

    # --- initialisation ------------------------------------------------------
    # "fan_in"    : std = 1/sqrt(fan_in) per Linear, residual output projections
    #               additionally scaled by 1/sqrt(2 * n_residual_blocks).
    # "flat_0.02" : the common GPT-style constant. Kept only so the report can
    #               show what it does to signal propagation through the causal
    #               mechanisms, where it attenuates by ~1e-4 per hop.
    init_scheme: str = "fan_in"
    # Residual-block count behind the 1/sqrt(2 n) damping of the output
    # projections. None = PARAMETER depth (prelude + core + coda), which for a
    # weight-tied loop understates the depth the stream actually traverses
    # (prelude + R*core + coda) and so hands the looped arm a larger residual
    # scale than a dense arm of equal effective depth (1/sqrt(16) vs 1/sqrt(48)
    # at the reference shape). train.py --residual-init sets it explicitly.
    init_n_res: Optional[int] = None
    init_embed_std: float = 0.02
    # "scaled": residual output projections (wo, w2, out_proj) drawn at
    #           fan-in std x 1/sqrt(2 n_res) (the package default, all runs <= v7).
    # "zero"  : the same projections start at exactly 0, so every residual branch
    #           contributes nothing at init and the init scale cannot differ
    #           between arms of different depth. train.py v8 defaults to "zero".
    init_out: str = "scaled"

    # --- depth layout: prelude -> recurrent core -> coda ---------------------
    n_prelude_layers: int = 2
    n_core_layers: int = 4        # this block is the one that is LOOPED
    n_coda_layers: int = 2

    # --- mixture of experts --------------------------------------------------
    use_moe: bool = True
    moe_every: int = 2            # every k-th layer in each stack is an MoE layer
    n_routed_experts: int = 8
    n_active_experts: int = 2
    n_shared_experts: int = 1
    moe_bias_update_rate: float = 1e-3  # auxiliary-loss-free load balancing
    # v8. False (default): each expert runs on the batch of tokens routed to it,
    # so WHICH rows share a GEMM -- and hence the BLAS kernel path and float
    # rounding -- depends on every other token's routing, future ones
    # included (measured: ~1e-6 logit differences). True: every expert runs on
    # all tokens and unrouted contributions are weighted 0, so each row's
    # result is bitwise independent of every other token, at ~3x the MoE-layer
    # FFN cost. The causality probe always switches its copy to exact mode.
    moe_exact_compute: bool = False

    def __post_init__(self) -> None:
        if self.d_head is None:
            self.d_head = self.d_model // self.n_heads
        assert self.n_heads % self.n_kv_heads == 0, "n_kv_heads must divide n_heads"
        assert self.n_active_experts <= self.n_routed_experts

    @property
    def ffn_hidden(self) -> int:
        h = int(self.ffn_mult * self.d_model)
        m = self.ffn_multiple_of
        return ((h + m - 1) // m) * m


@dataclass
class ReasoningConfig:
    """Latent recurrent reasoning core with adaptive halting."""

    r_min: int = 1                # always run at least this many core passes
    r_max: int = 8                # hard ceiling on core passes
    r_train_mean: float = 4.0     # mean of the sampled depth during training
    halt_prior_lambda: float = 0.25   # geometric prior p for the KL halting penalty
    halt_threshold: float = 0.95      # cumulative-probability stop at inference
    halt_bias_init: float = -3.0  # NOT a free choice: both a zero and a positive
                                  # halt bias are reported to collapse the majority
                                  # of runs into an inescapable shallow-halt
                                  # equilibrium (arXiv:2604.21999); ~-3 removes it.
    # Exit rule. "posthoc_confidence" is the default because post-hoc readouts on
    # fixed-prior-supervised trajectories match or beat jointly-trained gates
    # (arXiv:2607.20519); "learned_gate" is retained as the contested comparator.
    exit_rule: str = "posthoc_confidence"
    confidence_exit_threshold: float = 0.1   # epistemic variance below which to stop
    inject_prelude_each_step: bool = True   # re-inject the prelude state every loop
    # 0.0 = deterministic init from the prelude, which is what the one
    # parameter/data/token-matched study recommends (arXiv:2610.23036). The
    # stochastic variant is kept available as an ablation arm.
    state_init_std: float = 0.0
    truncated_bptt_steps: int = 2  # backprop through only the last k passes
    # A weight-tied loop without an explicit iteration index carries a provable
    # approximation-rate penalty (arXiv:2410.01405): the same function is asked
    # to play a different role at every depth with no way to tell which.
    loop_index_embedding: bool = True
    # "learned": an r_max-row table (n_steps is clamped to r_max, so the model
    # cannot be run deeper than it was built). "sinusoidal": a fixed
    # sin/cos code of the loop index with one learned gain -- defined for
    # every r, so n_steps may exceed r_max at inference (2R, 3R evaluations;
    # arXiv:2604.07822 reports depth extrapolation only for training R > 4).
    loop_index_embedding_kind: str = "learned"
    loop_update_gate: bool = True   # bound each loop's update or expect
                                    # degradation past a few dozen iterations
                                    # (arXiv:2610.11570)
    # v8: the halting probability is computed PER POSITION from that position's
    # state. Up to v7 it was mean-pooled over all T positions, so the PonderNet
    # weighting of the per-depth LM loss read future tokens (a training-time
    # leak; final-depth logits were unaffected). False reproduces v7 and is
    # used only to load pre-v8 checkpoints.
    halt_per_position: bool = True


@dataclass
class WorkspaceConfig:
    """Global-workspace attention bottleneck."""

    n_slots: int = 16             # capacity limit: the whole point of the module
    n_heads: int = 4
    write_temperature: float = 1.0
    slot_gate: bool = True        # GRU-style gate on slot updates (non-causal mode only)
    n_write_iters: int = 2        # iterative competition rounds (non-causal mode only)
    # v8. True = per-position slot states by a prefix-cumulative write, so the
    # slots read at position t are a function of tokens <= t only. False is the
    # original Slot-Attention-style write over ALL T tokens, which leaks future
    # tokens into every position of a decoder; it is kept for encoder-style use
    # and for loading pre-v8 checkpoints, and decoders refuse to build it.
    causal: bool = True
    # causal mode only. "competition": softmax over SLOTS per token, then a
    # cumulative attention-weighted mean (the workspace). "perceiver": softmax
    # over TOKENS <= t per slot, no competition (Perceiver/ISAB-style control).
    write_mode: str = "competition"
    # causal mode only. Where the write MLP acts. "slot" (default): on every
    # (position, slot) state after the cumulative write -- the <= v7 placement,
    # 8*T*S*D^2 FLOPs per visit. "token": on each token's written value BEFORE
    # the cumulative average (same parameters, 8*T*D^2) -- cheaper, but the
    # nonlinearity no longer acts on the aggregated slot content.
    causal_mlp: str = "slot"


@dataclass
class CausalConfig:
    """Differentiable structural-causal module.

    `graph_source` is the single most consequential setting in this file.

    "given"   (default) the adjacency is supplied by the caller. This is the
              only mode in which a causal claim is defensible. The Causal
              Hierarchy Theorem says no amount of observational fit yields
              interventional predictions (arXiv:2107.00793), and the whole
              differentiable-DAG-discovery lineage is matched by a trivial
              variance-sorting baseline and fails after standardisation
              (arXiv:2102.13647, arXiv:2303.18211). So the graph is an input.

    "induced" the structure head proposes the adjacency. Available for
              research use and for the structure-learning ablation, but it is
              NOT a discovery capability and must not be reported as one.
    """

    # Ablation switch for the causal-engine arm. When False the module is not
    # constructed at all, so the arm is a genuine removal rather than a module
    # that is built and then multiplied by zero.
    enabled: bool = True
    graph_source: str = "given"
    n_vars: int = 24              # latent causal variables extracted per sequence
    d_var: int = 64               # width of each variable's embedding
    adj_rank: int = 16            # low-rank factorisation of the adjacency logits
    adj_temperature: float = 0.5  # concrete/Gumbel temperature on edge gates
    n_message_steps: int = 3      # propagation steps over the (soft) DAG
    acyclicity: str = "logdet"    # {"logdet" (DAGMA), "expm" (NOTEARS)}
    dagma_s: float = 1.0          # DAGMA log-det domain parameter
    noise_dim: int = 16           # exogenous noise U per variable (abduction target)
    use_var_ordering: bool = True  # learned soft topological order as an edge prior


@dataclass
class MemoryConfig:
    """Episodic key-value memory with top-k retrieval.

    OFF BY DEFAULT. This is the one component the prior-art survey returned a
    null for rather than a weak positive: a kNN/DND datastore fails multi-hop
    reasoning even under oracle retrieval (arXiv:2408.11815), gives no long-tail
    benefit (arXiv:2503.22426), does not improve open-ended generation despite
    lower perplexity (arXiv:2305.14625), and a persistent tier across eight
    controlled dataset pairs produced +0.015 accuracy, 95% CI [-0.011, +0.046]
    (arXiv:2610.07782). The module is kept implemented and verified so it can be
    switched on as the treatment arm of an ablation -- not because the evidence
    supports shipping it.
    """

    enabled: bool = False
    n_slots: int = 2048
    d_key: int = 128
    d_value: int = 256
    top_k: int = 8
    write_gate_bias: float = -2.0  # start conservative: write rarely
    surprise_gated: bool = True    # modulate the write gate by prediction error


@dataclass
class WorldModelConfig:
    """Latent predictive (JEPA-style) forward model."""

    enabled: bool = True
    d_latent: int = 256
    horizon: int = 4              # rollout steps for the latent prediction loss
    ema_decay: float = 0.996      # target-encoder EMA; guards against collapse
    predictor_layers: int = 2
    action_dim: int = 64          # "action" = the intervention / plan token


@dataclass
class MetacogConfig:
    """Halting, confidence, routing and self-verification heads."""

    d_hidden: int = 256
    n_confidence_bins: int = 16   # discretised confidence for calibration training
    verifier_layers: int = 2
    route_options: int = 4        # {fast, deep, retrieve, intervene}
    evidential: bool = True       # output (mu, nu, alpha, beta) for epistemic uncertainty


@dataclass
class LossConfig:
    """Coefficients for the losses that WOULD be used if this were trained.

    Note what is NOT here. `counterfactual_identity` was dropped: the additive-
    noise mechanism makes abduct-then-predict exact by construction, so the
    term is identically zero and carries no gradient. It is an invariant the
    verification suite checks, not an objective. Writing it into the loss would
    have been a term that looked like it was doing work and was not.
    """

    lm: float = 1.0
    halt_kl: float = 0.01
    acyclicity: float = 1.0        # ramped by an augmented-Lagrangian schedule
    adj_l1: float = 0.01
    world_model: float = 0.5
    world_model_tokens: float = 0.2
    variance_covariance: float = 0.1   # VICReg-style anti-collapse term
    verifier_contrastive: float = 0.3
    calibration: float = 0.1
    metacog_nll: float = 0.1       # evidential NLL on the model's own error
    route: float = 0.01            # expected compute cost - entropy bonus
    route_entropy: float = 0.01
    effect_distill: float = 0.1
    moe_balance: float = 0.0       # 0.0 because balancing is bias-based, not loss-based
    router_z: float = 1e-3         # router logit-magnitude penalty, for MoE stability

    # active ONLY when interventional supervision is supplied. Without layer-2
    # or layer-3 data these are structurally zero -- see Pearl's causal
    # hierarchy theorem. The architecture cannot manufacture the signal.
    intervention_consistency: float = 0.5
    effect_supervised: float = 0.5
    structure_proposal: float = 0.2    # supervised structure prediction, not discovery
    verifier_supervised: float = 0.5   # external process labels, not self-judgement


@dataclass
class CarmaConfig:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    causal: CausalConfig = field(default_factory=CausalConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    metacog: MetacogConfig = field(default_factory=MetacogConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    name: str = "carma-dev"

    # ---------------------------------------------------------------- codecs
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, d: dict) -> "CarmaConfig":
        ctors = {
            "backbone": BackboneConfig,
            "reasoning": ReasoningConfig,
            "workspace": WorkspaceConfig,
            "causal": CausalConfig,
            "memory": MemoryConfig,
            "world_model": WorldModelConfig,
            "metacog": MetacogConfig,
            "loss": LossConfig,
        }
        sub = {k: ctors[k](**d[k]) for k in ctors if k in d}
        return cls(name=d.get("name", "carma"), **sub)


# --------------------------------------------------------------------------
# Named configurations.  Only `carma_tiny` and `carma_small` are meant to be
# instantiated on a laptop-class CPU; the larger ones exist so the analytic
# budget table has something to report.
# --------------------------------------------------------------------------

def carma_tiny() -> CarmaConfig:
    """Unit-test scale."""
    c = CarmaConfig(name="carma-tiny")
    c.backbone = BackboneConfig(
        vocab_size=4096, d_model=128, n_heads=4, n_kv_heads=2,
        n_prelude_layers=1, n_core_layers=2, n_coda_layers=1,
        n_routed_experts=4, n_active_experts=2, n_shared_experts=1,
        max_seq_len=512,
    )
    c.reasoning = ReasoningConfig(r_min=1, r_max=4, r_train_mean=2.0)
    c.workspace = WorkspaceConfig(n_slots=8, n_heads=2)
    c.causal = CausalConfig(n_vars=8, d_var=32, adj_rank=8, noise_dim=8)
    c.memory = MemoryConfig(n_slots=128, d_key=32, d_value=64, top_k=4)
    c.world_model = WorldModelConfig(d_latent=64, horizon=2, action_dim=16)
    c.metacog = MetacogConfig(d_hidden=64)
    return c


def carma_small() -> CarmaConfig:
    """The reference configuration that is actually instantiated here."""
    c = CarmaConfig(name="carma-small")
    c.backbone = BackboneConfig(
        vocab_size=32_000, d_model=512, n_heads=8, n_kv_heads=2,
        n_prelude_layers=2, n_core_layers=4, n_coda_layers=2,
        n_routed_experts=8, n_active_experts=2, n_shared_experts=1,
        max_seq_len=4096,
    )
    return c


def carma_base() -> CarmaConfig:
    """Analytic only."""
    c = CarmaConfig(name="carma-base")
    c.backbone = BackboneConfig(
        vocab_size=128_256, d_model=2048, n_heads=16, n_kv_heads=4,
        n_prelude_layers=4, n_core_layers=8, n_coda_layers=4,
        n_routed_experts=16, n_active_experts=2, n_shared_experts=1,
        max_seq_len=8192,
    )
    c.reasoning = ReasoningConfig(r_min=1, r_max=16, r_train_mean=6.0)
    c.workspace = WorkspaceConfig(n_slots=32, n_heads=8)
    c.causal = CausalConfig(n_vars=48, d_var=128, adj_rank=32, noise_dim=32)
    c.memory = MemoryConfig(n_slots=16_384, d_key=256, d_value=512, top_k=16)
    c.world_model = WorldModelConfig(d_latent=512, horizon=8, action_dim=128)
    c.metacog = MetacogConfig(d_hidden=1024)
    return c


def carma_large() -> CarmaConfig:
    """Analytic only."""
    c = CarmaConfig(name="carma-large")
    c.backbone = BackboneConfig(
        vocab_size=128_256, d_model=4096, n_heads=32, n_kv_heads=8,
        n_prelude_layers=6, n_core_layers=12, n_coda_layers=6,
        n_routed_experts=64, n_active_experts=6, n_shared_experts=2,
        max_seq_len=32_768,
    )
    c.reasoning = ReasoningConfig(r_min=1, r_max=32, r_train_mean=8.0)
    c.workspace = WorkspaceConfig(n_slots=64, n_heads=16)
    c.causal = CausalConfig(n_vars=96, d_var=256, adj_rank=64, noise_dim=64)
    c.memory = MemoryConfig(n_slots=131_072, d_key=512, d_value=1024, top_k=32)
    c.world_model = WorldModelConfig(d_latent=1024, horizon=16, action_dim=256)
    c.metacog = MetacogConfig(d_hidden=2048)
    return c


def carma_tiny_r6() -> CarmaConfig:
    """Unit-test scale, six core passes (the R > 4 regime of arXiv:2604.07822)."""
    c = carma_tiny()
    c.name = "carma-tiny-r6"
    c.reasoning = ReasoningConfig(r_min=1, r_max=6, r_train_mean=6.0)
    return c


def carma_small_r6() -> CarmaConfig:
    """Reference shape with six core passes. Same parameters as `small`;
    1.5x its core FLOPs, so dense_flops re-sizes to match."""
    c = carma_small()
    c.name = "carma-small-r6"
    c.reasoning = ReasoningConfig(r_min=1, r_max=6, r_train_mean=6.0)
    return c


PRESETS = {
    "tiny": carma_tiny,
    "small": carma_small,
    "tiny_r6": carma_tiny_r6,
    "small_r6": carma_small_r6,
    "base": carma_base,
    "large": carma_large,
}

# Training depth train.py uses when --r is not given. Existing presets keep 4.
PRESET_DEFAULT_R = {"tiny": 4, "small": 4, "base": 4, "large": 4, "tiny_r6": 6, "small_r6": 6}
