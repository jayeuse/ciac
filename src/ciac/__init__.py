"""ciac — Context Interpreter and Compiler."""

from ciac.client import Ciac
from ciac.interpreter import CompactInterpreter, VerboseInterpreter
from ciac.protocols import (
    AsyncEmbedder,
    CompactorLLM,
    Embedder,
    Interpreter,
    Store,
    Tokenizer,
)
from ciac.retrieval import interpret_records
from ciac.store import SQLiteStore
from ciac.tokenizer import ConservativeTokenizer
from ciac.types import (
    BufferStatus,
    ContextFlag,
    DroppedItem,
    DropReason,
    EvidenceStatus,
    FlagKind,
    InterpretPolicy,
    InterpretResult,
    InterpretTrace,
    KindPolicy,
    MatchedItem,
    RawBufferItem,
    Record,
)

__version__ = "0.1.0"

__all__ = [
    "AsyncEmbedder",
    "BufferStatus",
    "Ciac",
    "CompactInterpreter",
    "CompactorLLM",
    "ConservativeTokenizer",
    "ContextFlag",
    "DropReason",
    "DroppedItem",
    "Embedder",
    "EvidenceStatus",
    "FlagKind",
    "InterpretPolicy",
    "InterpretResult",
    "InterpretTrace",
    "Interpreter",
    "KindPolicy",
    "MatchedItem",
    "RawBufferItem",
    "Record",
    "SQLiteStore",
    "Store",
    "Tokenizer",
    "VerboseInterpreter",
    "__version__",
    "interpret_records",
]
