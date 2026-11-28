from .base import Brain, Result
from .external import ExternalBrain
from .kg import KgBrain
from .locus import LocusBrain
from .mcp_brain import McpBrain
from .ompa import OmpaBrain

# Real-engine adapters are exposed lazily — their modules import the optional
# dep at construction time, but importing the modules must not fail when the
# dep is absent.
from .locus_engine import LocusEngineBrain
from .ompa_engine import OmpaEngineBrain

__all__ = [
    "Brain", "Result",
    "LocusBrain", "OmpaBrain", "KgBrain", "ExternalBrain", "McpBrain",
    "LocusEngineBrain", "OmpaEngineBrain",
]
