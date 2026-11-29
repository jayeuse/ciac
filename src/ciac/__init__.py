"""ciac — Context Interpreter and Compiler."""

from ciac.client import Ciac
from ciac.compilers import LLMCompiler, RuleCompiler, chunk_text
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
from ciac.schemas import CompactionOp, CompactionPlan
from ciac.store import SQLiteStore
from ciac.tokenizer import ConservativeTokenizer
from ciac.types import (
    BufferStatus,
    CompileResult,
    CompileStatus,
    ContextFlag,
    DroppedItem,
    DropReason,
    EvidenceStatus,
    FlagKind,
    IngestItem,
    IngestResult,
    InterpretPolicy,
    InterpretResult,
    InterpretTrace,
    KindPolicy,
    MatchedItem,
    RawBufferItem,
    RebuildResult,
    Record,
)

__version__ = "0.1.0"

__all__ = [
    "AsyncEmbedder",
    "BufferStatus",
    "Ciac",
    "CompactInterpreter",
    "CompactionOp",
    "CompactionPlan",
    "CompactorLLM",
    "CompileResult",
    "CompileStatus",
    "ConservativeTokenizer",
    "ContextFlag",
    "DropReason",
    "DroppedItem",
    "Embedder",
    "EvidenceStatus",
    "FlagKind",
    "IngestItem",
    "IngestResult",
    "InterpretPolicy",
    "InterpretResult",
    "InterpretTrace",
    "Interpreter",
    "KindPolicy",
    "LLMCompiler",
    "MatchedItem",
    "RawBufferItem",
    "RebuildResult",
    "Record",
    "RuleCompiler",
    "SQLiteStore",
    "Store",
    "Tokenizer",
    "VerboseInterpreter",
    "__version__",
    "chunk_text",
    "interpret_records",
]
