"""Core Extensive-Form Game kernel: representation, compiler, sequence form, and exploitability certifier."""

from .efg import (
    ExploitabilityCertificate,
    ExtensiveFormGame,
    ImperfectRecallError,
    InfoSet,
    Node,
    NodeType,
    SequenceForm,
    StrategyProfile,
)
from .compiler import GameBuilder, compile_game_spec_ir
from .nplayer_efg import (
    JointCorrelatedDistribution,
    NPlayerEquilibriumCertificate,
    NPlayerExtensiveFormGame,
    NPlayerGameBuilder,
    NPlayerInfoSet,
    NPlayerNode,
    NPlayerStrategyProfile,
    compile_nplayer_game_spec_ir,
    from_two_player_game,
)
from .verifier import DominanceFinding, FormalProofReceipt, find_strictly_dominated_actions, formally_verify_equilibrium

__all__ = [
    "DominanceFinding",
    "ExploitabilityCertificate",
    "ExtensiveFormGame",
    "FormalProofReceipt",
    "GameBuilder",
    "ImperfectRecallError",
    "InfoSet",
    "JointCorrelatedDistribution",
    "NPlayerEquilibriumCertificate",
    "NPlayerExtensiveFormGame",
    "NPlayerGameBuilder",
    "NPlayerInfoSet",
    "NPlayerNode",
    "NPlayerStrategyProfile",
    "Node",
    "NodeType",
    "SequenceForm",
    "StrategyProfile",
    "compile_game_spec_ir",
    "compile_nplayer_game_spec_ir",
    "find_strictly_dominated_actions",
    "formally_verify_equilibrium",
    "from_two_player_game",
]
