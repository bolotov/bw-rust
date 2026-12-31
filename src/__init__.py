import os
from pathlib import Path
from bw.config import Config
from bw.language import LanguageSettings

from bw.rewriters import (
    ComplexDestructuringRewriter,
    DocStringToCommentRewriter,
    FStringJoinRewriter,
    ComprehensionRewriter, GeneratorRewriter,
    IgnoredAssignRewriter,
    InferredAnnAssignRewriter,
    LoopElseRewriter,
    PrintBoolRewriter,
    PythonMainRewriter,
    StrStrRewriter,
    UnpackScopeRewriter,
    WithToBlockTransformer,
)
from typing import Mapping

from .inference import infer_rust_types
from .rewriters import (
    RustLoopIndexRewriter,
    RustNoneCompareRewriter,
    RustStringJoinRewriter,
)
from .transpiler import RustTranspiler


def settings(
    config: Config | None = None, env: Mapping[str, str] = os.environ
) -> LanguageSettings:
    # Extract config fields with defaults
    extension = config.extension if config else False
    no_prologue = config.no_prologue if config else False

    # Build transpiler first to access its properties
    rust_transpiler = RustTranspiler(extension, no_prologue)

    # -------------------------------------------------------------------------
    # MARK:️ REWRITERS (Declarative Pipeline)
    # -------------------------------------------------------------------------

    # 1. Standard structural rewriters (pre-inference)
    rewriters = (
        ComprehensionRewriter(rust_transpiler),
        GeneratorRewriter(rust_transpiler),
        PythonMainRewriter(rust_transpiler),
        FStringJoinRewriter(rust_transpiler),
        DocStringToCommentRewriter(rust_transpiler),
        WithToBlockTransformer(rust_transpiler),
        IgnoredAssignRewriter(rust_transpiler, unpack=True),
        RustNoneCompareRewriter(),
    )

    # 2. Finalization rewriters (post-inference)
    post_rewriters = (
        PrintBoolRewriter(rust_transpiler),
        # Rust supports a.contains(b) natively
        StrStrRewriter(rust_transpiler, format_string="{right}.contains({left})"),
        UnpackScopeRewriter(rust_transpiler),
        LoopElseRewriter(rust_transpiler),
        InferredAnnAssignRewriter(rust_transpiler),
        # Rust-specific cleanup rewriters
        # RustLoopIndexRewriter(rust_transpiler),
        # RustStringJoinRewriter(rust_transpiler),
    )

    return LanguageSettings(
        transpiler=rust_transpiler,
        ext=".rs",
        display_name="Rust",
        formatter=(
            "rustfmt",
            "--edition=2021",
        ),
        rewriters=rewriters,
        transformers=(infer_rust_types,),
        post_rewriters=post_rewriters,
        linter=(
            str(
                Path(__file__).parent.parent
                / "scripts"
                / "rust-runner.sh"
            ),
            "lint",
        ),
        indent="    ",
    )
