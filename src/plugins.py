import ast
import functools
import textwrap
from typing import Any, Callable

from bw.ast_helpers import ensure_node_meta
from bw.ast_utils import get_id
from bw.base_types import CallableBoolTuple, DispatchTable


class RustTranspilerPlugins:
    def __init__(self, transpiler: Any):
        self.transpiler = transpiler
        self._usings: set[str] = set()
        self._allows: set[str] = set()
        self._features: set[str] = set()
        self._module: str = transpiler.module_name

    def meta(self, node: ast.AST) -> Any:
        return getattr(self, "transpiler", self).meta(node)

    def visit_argparse_dataclass(self, node: ast.ClassDef) -> str | None:
        fields: list[str] = []
        declaration: str
        typename_with_default: tuple[str | None, ast.AST | None]
        for (
            declaration,
            typename_with_default,
        ) in self.meta(node).declarations_with_defaults.items():
            typename, default_value = typename_with_default
            if typename is None:
                return None
            if default_value is not None and typename != "bool":
                default_value = getattr(self, "transpiler", self).visit(
                    default_value
                )
                default_value_str = f', default_value = "{default_value}"'
            else:
                default_value_str = ""
            fields.append(
                f"#[structopt(short, long{default_value_str})]\n"
                f"pub {declaration}: {typename},"
            )

        fields_joined = "\n".join(fields)
        self._usings.add("structopt::StructOpt")
        clsdef = "\n" + textwrap.dedent(f"""\
        #[derive(Debug, StructOpt)]
        #[structopt(name = "{self._module}", about = "Placeholder")]
        struct {node.name} {{
            {fields_joined}
        }}
        """)
        return clsdef

    def visit_open(self, node: ast.Call, vargs: list[str]) -> str:
        # 1. Extract file and mode (default 'r')
        filename = vargs[0]

        # Extract mode string safely from raw AST node args
        # Note: vargs are visited strings, but we need the raw AST to get
        # the mode value
        mode_str = "r"  # Default mode
        node_args = getattr(node, "args", [])
        if len(node_args) > 1:
            mode_arg = node_args[1]
            if isinstance(mode_arg, ast.Constant):
                # WAS: mode_str = mode_arg.value  # REQUIREMENT: Python 3.8+ only
                mode_str = getattr(mode_arg, "value")
                # (no pre-Constant AST support)
            else:
                raise ValueError(
                    f"Unsupported AST node type for mode "
                    f"string: {type(mode_arg)}, node: {mode_arg}"
                )
        elif len(node.keywords) > 0:
            # Check for mode in keyword arguments (open(..., mode="w"))
            for kw in node.keywords:
                if kw.arg == "mode":
                    if isinstance(kw.value, ast.Constant):
                        mode_str = kw.value.value
                    else:
                        raise ValueError(
                            f"Unsupported AST node type for mode "
                            f"string: {type(kw.value)}"
                        )
                    break

        is_binary = "b" in str(mode_str)

        # Base usings always required for non-trivial opens
        self._usings.add("std::fs::OpenOptions")
        self._usings.add("std::fs::File")

        # 2. Map Python modes to Rust OpenOptions methods & Pylib usings
        mapping: dict[str, tuple[set[str], str]] = {
            "r": (
                {"pylib::FileReadString"} if not is_binary else set(),
                ".read(true)",
            ),
            "w": (
                {"pylib::FileWriteString"} if not is_binary else set(),
                ".write(true).create(true).truncate(true)",
            ),
            "a": (set(), ".append(true).create(true)"),
            "x": (set(), ".write(true).create_new(true)"),
            "+": (set(), ".read(true).write(true)"),
        }

        # 3. Functional pipeline: Filter -> Map -> Aggregate
        active_configs: list[tuple[set[str], str]] = [
            mapping[c] for c in str(mode_str) if c in mapping
        ]

        # Combine all method calls into one string
        opts_methods = "".join(conf[1] for conf in active_configs)

        # Update all usings at once
        for usings, _ in active_configs:
            self._usings.update(usings)

        # Mark the node as having a result type for further processing
        self.meta(node).has_result_type = True

        # 4. Handle the "simple read" optimization
        if mode_str in ["r", "rt"]:
            return f"File::open({filename})"

        return f"OpenOptions::new(){opts_methods}.open({filename})"

    def visit_read(self, node: ast.Call, vargs: list[str]) -> str:
        if len(vargs) == 0:
            return "read_string()"
        elif len(vargs) == 1:
            self._usings.add("pylib::FileReadBytes")
            return f"std::str::from_utf8(&read_bytes({vargs[0]})?)"
        raise Exception("read() with more than one argument")

    def visit_write(self, node: ast.Call, vargs: list[str]) -> str:
        if len(vargs) == 1:
            return f"write_string({vargs[0]})"
        elif len(vargs) == 2:
            # TODO: This should be based on the type of the argument, not len
            self._usings.add("pylib::FileWriteBytes")
            return f"write_bytes({vargs[0]})"
        raise Exception("write() with more than one argument")

    @staticmethod
    def visit_named_temp_file(node: ast.Call, vargs: list[str]) -> str:
        ensure_node_meta(node).annotation = ast.Name(
            id="tempfile._TemporaryFileWrapper"
        )

        # Mark the node as having a result type for further processing
        ensure_node_meta(node).has_result_type = True

        return "NamedTempFile::new()"

    @staticmethod
    def visit_textio_read(node: ast.Call, vargs: list[ast.AST]):
        # TODO: need to handle the case where the file is opened in binary mode
        return None

    @staticmethod
    def visit_textio_write(node: ast.Call, vargs: list[ast.AST]):
        # TODO
        return None

    @staticmethod
    def visit_range(node: ast.Call, vargs: list[str]) -> str:
        match len(node.args):
            case 1:
                return f"(0..{vargs[0]})"
            case 2:
                return f"({vargs[0]}..{vargs[1]})"
            case 3:
                return f"({vargs[0]}..{vargs[1]}).step_by({vargs[2]})"
            case _:
                raise Exception(
                    f"Encountered range() call with invalid number "
                    f"of parameters: {len(node.args)} "
                    f"for range({vargs})."
                )

    @staticmethod
    def visit_print(node: ast.Call, vargs: list[str]) -> str:
        # Fix for clippy::print_literal
        if (
            len(vargs) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(getattr(node.args[0], "value", None), str)
        ):
            # Print single literal string directly
            return f"println!({vargs[0]});"

        placeholders: list[str] = []
        for _ in node.args:
            placeholders.append("{}")

        placeholders_str = " ".join(placeholders)
        vargs_str = ", ".join(vargs)
        if vargs:
            return f'println!("{placeholders_str}", {vargs_str});'
        return 'println!("");'

    def visit_exit(self, node: ast.Call, vargs: list[str]) -> str:
        self._allows.add("unreachable_code")
        return f"std::process::exit({vargs[0]})"

    def visit_min_max(
        self, node: ast.Call, vargs: list[str], is_max: bool
    ) -> str:
        self._usings.add("std::cmp")
        min_max = "max" if is_max else "min"
        transpiler = getattr(self, "transpiler", self)
        transpiler.typename_from_annotation(
            node.args[0]
        )  # This line is to ensure that
        # the annotation is processed and available for type checking.
        if hasattr(node.args[0], "container_type"):
            self.meta(node).has_result_type = True
            return f"{vargs[0]}.iter().{min_max}()"

        annotation = self.meta(node.args[0]).annotation
        if annotation and get_id(annotation) == "float":
            self._usings.add("float-ord::FloatOrd")
            vargs = [f"FloatOrd({arg})" for arg in vargs]
            all_vargs = ", ".join(vargs)
            return f"cmp::{min_max}({all_vargs}).0"

        all_vargs = ", ".join(vargs)
        return f"cmp::{min_max}({all_vargs})"

    @staticmethod
    def visit_cast(node: ast.Call, vargs: list[str], cast_to: str) -> str:
        if not vargs:
            if cast_to == "i32":
                return "0"
            elif cast_to == "f64":
                return "0.0"
        if vargs[0].endswith(f" as {cast_to}"):
            return vargs[0]
        return f"{vargs[0]} as {cast_to}"

    @staticmethod
    def visit_asyncio_run(node: ast.Call, vargs: list[str]) -> str:
        return f"block_on({vargs[0]})"


FIXED_SIZE_INT_MAP: DispatchTable = {
    f: functools.partial(
        RustTranspilerPlugins.visit_cast,  # First positional arg (no label)
        cast_to=f,
    )
    for f in ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64")
}

# small one-liners are inlined here as lambdas
SMALL_DISPATCH_MAP: DispatchTable = {
    "str": lambda n, vargs: f"&{vargs[0]}.to_string()" if vargs else '""',
    "len": lambda n, vargs: f"{vargs[0]}.len() as i32",
    "enumerate": lambda n, vargs: f"{vargs[0]}.iter().enumerate()",
    "sum": lambda n, vargs: f"{vargs[0]}.iter().sum()",
    "int": functools.partial(RustTranspilerPlugins.visit_cast, cast_to="i32"),
    "bool": lambda n, vargs: f"({vargs[0]} != 0)" if vargs else "false",
    "float": functools.partial(
        RustTranspilerPlugins.visit_cast, cast_to="f64"
    ),
    # as usize below is a hack to pass comb_sort.rs. Need a better solution
    "floor": lambda n, vargs: f"{vargs[0]}.floor() as i32",
    "reversed": lambda n, vargs: f"{vargs[0]}.iter().rev()",
    "map": lambda n, vargs: f"{vargs[1]}.iter().map({vargs[0]})",
    "filter": lambda n, vargs: f"{vargs[1]}.into_iter().filter({vargs[0]})",
    "list": lambda n, vargs: f"{vargs[0]}.collect::<Vec<_>>()",
    "asyncio.run": RustTranspilerPlugins.visit_asyncio_run,
    **FIXED_SIZE_INT_MAP,
}

SMALL_USINGS_MAP = {
    "asyncio.run": "futures::executor::block_on",
}

DISPATCH_MAP: DispatchTable = {
    "max": functools.partial(RustTranspilerPlugins.visit_min_max, is_max=True),
    "min": functools.partial(
        RustTranspilerPlugins.visit_min_max, is_max=False
    ),
    "range": RustTranspilerPlugins.visit_range,
    "xrange": RustTranspilerPlugins.visit_range,
    "print": RustTranspilerPlugins.visit_print,
}

MODULE_DISPATCH_TABLE = {
    "tempfile.NamedTemporaryFile": "tempfile::NamedTempFile",
    "pyanyhow.Result": "anyhow::Result",
    "pyanyhow.Error": "anyhow::Error",
}

DECORATOR_DISPATCH_TABLE: dict[Any, Callable[..., Any]] = {
    "argparse_dataclass.dataclass": RustTranspilerPlugins.visit_argparse_dataclass
}

CLASS_DISPATCH_TABLE: dict[Any, Callable[..., Any]] = {
    "argparse_dataclass.dataclass": RustTranspilerPlugins.visit_argparse_dataclass
}

ATTR_DISPATCH_TABLE: DispatchTable = {
    "temp_file.name": lambda self, node, value, attr: f"{value}.path()",
    "sys.argv": lambda self, node, value, attr: (
        self._usings.add("std::env"),
        "env::args().map(|s| &*Box::leak(s.into_boxed_str())).collect()",
    )[1],
}

CONSTANTS_MAP = {
    None: "None",
    True: "true",
    False: "false",
}


# MARK: Components of FUNC_DISPATCH_TABLE

STRING_DISPATCH: dict[str, CallableBoolTuple] = {
    "parse_args": (lambda self, node, vargs: "::from_args()", False),
    "read": (RustTranspilerPlugins.visit_read, True),
    "write": (RustTranspilerPlugins.visit_write, True),
    "close": (lambda self, node, vargs: "drop()", False),
    "Error": (lambda self, node, vargs: f"anyhow::bail!({vargs[0]})", False),
}

FUNC_OBJ_DISPATCH: dict[Any, CallableBoolTuple] = {
    "open": (RustTranspilerPlugins.visit_open, True),
    "tempfile.NamedTemporaryFile": (RustTranspilerPlugins.visit_named_temp_file, True),
    "math.pow": (
        lambda self, node, vargs: f"{vargs[0]}.powf({vargs[1]})",
        False,
    ),
    "math.sin": (lambda self, node, vargs: f"{vargs[0]}.sin()", False),
    "math.cos": (lambda self, node, vargs: f"{vargs[0]}.cos()", False),
    "math.tan": (lambda self, node, vargs: f"{vargs[0]}.tan()", False),
    "math.asin": (lambda self, node, vargs: f"{vargs[0]}.asin()", False),
    "math.acos": (lambda self, node, vargs: f"{vargs[0]}.acos()", False),
    "math.atan": (lambda self, node, vargs: f"{vargs[0]}.atan()", False),
    "time.time": (lambda self, node, vargs: "pylib::time()", False),
    "random.seed": (
        lambda self, node, vargs: f"pylib::random::reseed_from_f64({vargs[0]})",
        False,
    ),
    "random.random": (
        lambda self, node, vargs: "pylib::random::random()",
        False,
    ),
    "os.unlink": (
        lambda self, node, vargs: f"std::fs::remove_file({vargs[0]})",
        True,
    ),
    "sys.exit": (RustTranspilerPlugins.visit_exit, True),
}


METHOD_DISPATCH: dict[Any, CallableBoolTuple] = {
    "io.TextIOWrapper.read": (RustTranspilerPlugins.visit_textio_read, True),
    "io.TextIOWrapper.write": (RustTranspilerPlugins.visit_textio_write, True),
    "argparse_dataclass.ArgumentParser.parse_args": (
        lambda self, node, vargs: "::from_args()",
        False,
    ),
}
# HACK: this is a method, but we want to dispatch on the function object,
# not the string "ArgumentParser.parse_args"

# HACKs: remove all string based dispatch here, once we replace
# them with type based dispatch.

# Type-based dispatch can be improved, complemented by string-based
# dispatch for edge cases that are hard to handle with types
# (e.g. functions that are used both as functions and as methods, like open())

# The LAST bool in the tuple indicates whether the function is "complex"
# - True - needs to be visited
# - False can be inlined as a one-liner


FUNC_DISPATCH_TABLE: dict[Any, CallableBoolTuple] = {
    **STRING_DISPATCH,
    **FUNC_OBJ_DISPATCH,
    **METHOD_DISPATCH,
}

FUNC_USINGS_MAP: dict[Any, str] = {
    "time.time": "pylib",
    "random.seed": "pylib",
    "random.random": "pylib",
}
