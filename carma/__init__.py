"""CARMA - Causal-Abductive Recurrent Metacognitive Architecture.

An architecture study. The model is built and structurally verified; it is
deliberately NOT trained, and nothing here should be read as a claim about
reasoning performance.
"""

from .config import (CarmaConfig, BackboneConfig, ReasoningConfig, WorkspaceConfig,
                     CausalConfig, MemoryConfig, WorldModelConfig, MetacogConfig,
                     LossConfig, PRESETS, carma_tiny, carma_small, carma_base, carma_large)
from .primitives import (RMSNorm, RotaryCache, GroupedQueryAttention, SwiGLU,
                         MoEFeedForward, TransformerBlock, causal_mask)
from .workspace import GlobalWorkspace
from .causal import CausalEngine, GraphInducer, acyclicity
from .memory import EpisodicMemory
from .world_model import LatentWorldModel
from .metacog import (MetacognitiveController, halting_distribution,
                      kl_to_geometric, expected_depth, ROUTES)
from .model import CarmaModel

__version__ = "0.1.0"
__all__ = [
    "CarmaConfig", "BackboneConfig", "ReasoningConfig", "WorkspaceConfig",
    "CausalConfig", "MemoryConfig", "WorldModelConfig", "MetacogConfig", "LossConfig",
    "PRESETS", "carma_tiny", "carma_small", "carma_base", "carma_large",
    "RMSNorm", "RotaryCache", "GroupedQueryAttention", "SwiGLU", "MoEFeedForward",
    "TransformerBlock", "causal_mask", "GlobalWorkspace", "CausalEngine",
    "GraphInducer", "acyclicity", "EpisodicMemory", "LatentWorldModel",
    "MetacognitiveController", "halting_distribution", "kl_to_geometric",
    "expected_depth", "ROUTES", "CarmaModel",
]
