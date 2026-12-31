import ast
import textwrap
from collections.abc import Sequence  # , Iterable
from pathlib import Path
from typing import Any, Callable

from bw.ast_helpers import (
    find_previous_variable_definition,
    find_variable_definition,
    get_scopes,
)
from bw.ast_predicates import (
    is_void_function,
    is_global,
    is_mutable,
    is_number,
    defined_before,
)
from bw.ast_utils import get_id
from bw.base_types import LanguageTraits
from bw.exceptions import AstClassUsedBeforeDeclaration
from bw.indentation import IndentationMixin
from bw.inference import is_reference
from bw.transformers.function_transformer import FunctionTransformer
from bw.uninferable import UninferableType
from bw.utilities.case_utils import camel_case
from .clike import RustTranspilerBase
from .inference import get_inferred_rust_type, map_type
from .plugins import (
    ATTR_DISPATCH_TABLE,
    CLASS_DISPATCH_TABLE,
    CONSTANTS_MAP,
    DISPATCH_MAP,
    FUNC_DISPATCH_TABLE,
    FUNC_USINGS_MAP,
    MODULE_DISPATCH_TABLE,
    SMALL_DISPATCH_MAP,
    SMALL_USINGS_MAP,
)


class RustTranspiler(RustTranspilerBase, IndentationMixin):
    _default_type = "_"
    _constants_map = CONSTANTS_MAP
    _traits = LanguageTraits(
        static_separator="::",
        import_separator="::",
        list_methods={"append": "push"},
    )
    _generator_strategy = "native"

    def __init__(
        self,
        extension: bool = False,
        no_prologue: bool = False,
    ):
        super().__init__()
        self._extension = extension
        self._rust_ignored_module_set = {"argparse_dataclass"}
        self._no_prologue = no_prologue
        self._dispatch_map = DISPATCH_MAP
        self._small_dispatch_map = SMALL_DISPATCH_MAP
        self._small_usings_map = SMALL_USINGS_MAP
        self._func_dispatch_table = FUNC_DISPATCH_TABLE
        self._func_usings_map = FUNC_USINGS_MAP
        self._attr_dispatch_table = ATTR_DISPATCH_TABLE
        self._class_dispatch_table = CLASS_DISPATCH_TABLE
        self._allows: set[str] = set()
        self._rust_mods: set[str] = set()

    def usings(self) -> str:
        """Generate Rust use statements and dependency metadata."""
        if self._extension:
            self._usings.add("pyo3::prelude::*")
            self._usings.add("pyo3::wrap_pyfunction")
        usings = self.get_usings()
        deps = sorted(
            {
                mod.split("::")[0]
                for mod in usings
                if not mod.startswith("std:")
            }
        )
        crates = [dep.replace("-", "_") for dep in deps]
        externs = [f"extern crate {dep};" for dep in crates]
        externs += [f"mod {dep};" for dep in self._rust_mods]
        deps_str = "\n//! ".join([f'{dep} = "*"' for dep in deps])
        externs_joined = "\n".join(externs)
        uses = [
            mod.replace("-", "_")
            for mod in usings
            if mod not in ("strum", "lazy_static", "float-ord")
            and mod not in deps
        ]
        uses_joined = "\n".join(f"use {mod};" for mod in uses)
        # This should not contain lints which mask possibly erroneous semantics,
        # e.g. float_cmp
        # Those, and lints triggered by explicitly bad test logic, belong in
        # .github/workflows/clippy.yml
        # Removed lints:
        #
        # #![allow(clippy::comparison_to_empty)]
        # #![allow(clippy::needless_return)]
        # #![allow(clippy::print_literal)]
        # #![allow(clippy::useless_vec)]
        #
        # #![allow(clippy::redundant_static_lifetimes)]
        # https://github.com/adsharma/bw/issues/266
        #
        lint_ignores = textwrap.dedent("""
        #![allow(clippy::assertions_on_constants)]
        #![allow(clippy::eq_op)]
        #![allow(clippy::nonminimal_bool)]
        #![allow(clippy::ptr_arg)]
        #![allow(clippy::unnecessary_cast)]
        #![allow(clippy::upper_case_acronyms)]
        #![allow(non_camel_case_types)]
        #![allow(non_snake_case)]
        #![allow(non_upper_case_globals)]
        #![allow(unused_imports)]
        #![allow(unused_mut)]
        """) if not self._no_prologue else ""
        lint_ignores += "\n".join(
            f"#![allow({allow})]" for allow in self._allows
        )
        cargo_toml = f"""\
        //! ```cargo
        //! [package]
        //! edition = "2021"
        //! [dependencies]
        //! {deps_str}
        //! ```
        """
        return f"{cargo_toml}\n{lint_ignores}\n\n{externs_joined}\n{uses_joined}\n"

    def features(self) -> str:
        if self._features:
            features = ", ".join(sorted(list(set(self._features))))
            return f"#![feature({features})]"
        return ""

    def extension_module(self, tree: ast.AST) -> str:
        if self._extension:
            funcs: list[str] = []
            tx = FunctionTransformer(self)
            tx.visit(tree)
            for f in self.meta(tree).defined_functions:
                fname = f.name
                if fname.startswith("_"):
                    continue
                funcs.append(
                    f"m.add_function(wrap_pyfunction!({fname}, m)?)?;"
                )
            # Indent function additions cleanly using self.indent string
            funcs_str = f"\n{self.indent}".join(funcs)

            filename = self.meta(tree).filename
            module_name = Path(filename).stem if filename else "mod"
            return textwrap.dedent(f"""\
                    #[pymodule]
                    fn {module_name}(_py: Python, m: &PyModule) -> PyResult<()> {{
                        {funcs_str}

                        Ok(())
                    }}
                    """)
        return ""

    def visit_Expr(self, node: ast.Expr) -> str:
        if hasattr(node, "unused"):
            self._allows.add("clippy::no_effect")
        return super().visit_Expr(node)

    def render_docstring(self, node: ast.AST) -> str:
        """Render Rust-style doc comments (///)."""
        doc = self.meta(node).docstring_comment
        if doc:
            lines = doc.strip().split("\n")
            return "\n".join(f"/// {line}" for line in lines) + "\n"
        return ""

    def visit_FunctionDef(
            self,
            node: ast.FunctionDef | ast.AsyncFunctionDef,
            async_prefix: str = "",
    ) -> str:
        docstring = self.render_docstring(node)
        body = "\n".join([self.visit(n) for n in node.body])

        typenames, args = self.visit_arguments(node.args)
        # this MUST be : tuple[list[str], list[str]]

        typename: list[str] | str | UninferableType | None

        args_list: list[str] = []
        if args and args[0] == "self":
            del typenames[0]
            del args[0]
            args_list.append("&self")

        is_python_main = self.meta(node).python_main
        if is_python_main:
            self._usings.add("anyhow::Result")

        typedecls: list[str] = []
        index = 0
        for i in range(len(args)):
            typename = typenames[i]
            arg = args[i]

            if typename == "T":
                typename = f"T{index}"
                typedecls.append(typename)
                index += 1
            args_list.append(f"{arg}: {typename}")

        return_type = "" if not is_python_main else "-> Result<()>"
        if node.returns:
            typename = self.generic_typename_from_type_node(node.returns)
            if self.meta(node.returns).needs_reference:
                typename = f"&{typename}"
            if self.meta(node).is_python_result:
                if self.meta(node).no_return:
                    typename = None
                else:
                    typename = self.generic_typename_from_type_node(
                        node.returns
                    )

                if isinstance(typename, str):
                    typename = map_type(
                        typename, extension=True, return_type=True
                    )
                else:
                    typename = None

            if typename and typename != "_":
                return_type = f"-> {typename}"
        else:
            if not is_void_function(node):
                return_type = "-> RT"
                typedecls.append("RT")

        template = ""
        if len(typedecls) > 0:
            typedecls_str = ", ".join(typedecls)
            template = f"<{typedecls_str}>"

        extension = "#[pyfunction]\n" if self._extension else ""
        res_args_list = ", ".join(args_list)

        func_sig = (
            f"pub {async_prefix}fn {node.name}{template}({res_args_list})"
        )
        funcdef = f"{extension}{func_sig} {return_type}".strip()

        return_success = "Ok(())" if is_python_main else ""
        # Integrate self.indent string
        body_indented = self.do_indent(body)
        return f"{docstring}{funcdef} {{\n{body_indented}\n{self.indent}{return_success}\n}}\n"
        # TODO: generalize this to functions that return Result<T, E>

    def visit_Expr(self, node: ast.Expr) -> str:
        value = self.visit(node.value)
        if value.endswith(self._statement_separator):
            return value
        return f"{value}{self._statement_separator}"

    def visit_arg(self, node: ast.arg) -> tuple[str | None, str]:
        # Safely extract the identifier, defaulting to empty string if None
        node_id = get_id(node) or ""

        if node_id == "self":
            return None, "self"

        typename = "T"

        node_meta = self.meta(node)
        if node_meta.annotation is not None:
            # 1. Route to the correct annotation extraction
            # based on extension mode
            raw_ann: list[str] | str | UninferableType | None
            if self._extension or node_meta.container_type is not None:
                raw_ann = self.generic_typename_from_annotation(node)
            else:
                raw_ann = self.typename_from_annotation(node)

            # 2. Safely resolve the Mypy
            # Union (list[str] | str | Uninferable | None)
            if isinstance(raw_ann, list) and raw_ann:
                raw_ann_str = str(raw_ann[0])
            elif isinstance(raw_ann, str):
                raw_ann_str = raw_ann
            else:
                raw_ann_str = self._default_type

            # 3. Map to Rust/PyO3 type
            typename = map_type(raw_ann_str, extension=self._extension)

            # Fix for clippy::ptr_arg: prefer &str over &String for arguments
            if not self._extension and typename == "String":
                typename = "&str"
            elif node_meta.container_type is not None and not self._extension:
                # 4. Handle Reference and Mutability Safely
                # IMPORTANT: PyO3 (extension=True) handles its own container
                mut = "mut " if is_mutable(get_scopes(node), node_id) else ""
                typename = f"&{mut}{typename}"

        return typename, node_id

    def visit_Return(self, node: ast.Return) -> str:
        fn_def = None
        scopes = get_scopes(node)
        for scope in scopes:
            if isinstance(scope, ast.FunctionDef):
                fn_def = scope
                break

        # Check if this is the last statement in the function to avoid clippy::needless_return
        is_last = False
        if fn_def and node in fn_def.body:
            if fn_def.body[-1] == node:
                is_last = True

        node_value = getattr(node, "value", None)
        if node_value is not None:
            ret = self.visit(node_value)
            if fn_def:
                if self.meta(fn_def).is_python_result:
                    # TODO: Design a more robust solution for this
                    # For now, PyResult and references don't mix
                    if ret.startswith("&"):
                        ret = ret[1:]
                    ret = f"Ok({ret})"
                return_type = self.typename_from_annotation(
                    fn_def, attr="returns"
                )

                value_type = get_inferred_rust_type(node_value)

                if is_reference(node_value):
                    # FIX: Safely evaluate if a return annotation exists before
                    # checking its properties
                    needs_ref = True
                    fn_def_returns = self.meta(fn_def).annotation
                    if fn_def_returns is not None:
                        needs_ref = self.meta(fn_def_returns).needs_reference

                    if not needs_ref:
                        # Handle other container types if needed
                        ret = f"{ret}.to_vec()"

                if return_type != value_type and value_type is not None:
                    ret = f"{ret} as {return_type}"
                    return f"return {ret};"

            if is_last:
                return ret
            return f"return {ret};"
        if fn_def:
            if self.meta(fn_def).is_python_result:
                ret = "Ok(())"
                if is_last:
                    return ret
                return f"return {ret};"
        if is_last:
            return ""
        return "return;"

    def visit_Lambda(self, node: ast.Lambda) -> str:
        _, args = self.visit_arguments(node.args)
        args_string = ", ".join(args)
        body = self.visit(node.body)
        return f"|{args_string}| {body}"

    def resolve_dispatch_key(self, fname: str) -> type | Callable[..., Any] | str | None:
        # Can be used  in other places where we want to support Rust-like
        # syntax for lookups, e.g. in visit_Attribute for static method calls
        fname_for_lookup = fname.replace("::", ".")
        return super().resolve_dispatch_key(fname_for_lookup)

    @staticmethod
    def _func_name_split(fname: str) -> tuple[str, str]:
        """Rust-like syntax handling/splitting,
        e.g. std::io::println instead of std.io.println"""
        # string based fallback
        splits = fname.rsplit("::", maxsplit=1)
        # NOTE: maxsplit=1 used here to split only on the last occurrence

        match len(splits):
            case 2:
                return splits[0], splits[1]
            case _:
                return "", splits[0]

    def _visit_struct_literal(
        self, node: ast.Call, fname: str, fndef: ast.ClassDef
    ) -> str:
        vargs: list[str] = []  # visited args
        fn_def_meta = self.meta(fndef)
        if fn_def_meta.declarations is None:
            raise AstClassUsedBeforeDeclaration(fndef, node)

        if node.args:
            for arg_node, decl in zip(
                node.args, fn_def_meta.declarations.keys()
            ):
                visited_arg = self.visit(arg_node)
                if decl in self._keywords:
                    decl += "_"
                vargs += [f"{decl}: {visited_arg}"]

        if node.keywords:
            for kw in node.keywords:
                value = self.visit(kw.value)
                if kw.arg in self._keywords:
                    kw.arg += "_"
                vargs += [f"{kw.arg}: {value}"]

        args = ", ".join(vargs)
        return f"{fname}{{{args}}}"

    def visit_Call(self, node: ast.Call) -> str:
        fname = self.visit(node.func)
        fndef = find_variable_definition(get_scopes(node), fname)

        if isinstance(fndef, ast.ClassDef):
            return self._visit_struct_literal(node, fname, fndef)

        vargs: list[str] = []  # visited args
        if node.args:
            vargs += [self.visit(a) for a in node.args]
        if node.keywords:
            vargs += [self.visit(kw.value) for kw in node.keywords]

        ret = self._dispatch(node, fname, vargs)
        node_result_type = self.meta(node).has_result_type or False
        node_func_result_type = self.meta(node.func).has_result_type or False
        unwrap = "?" if node_result_type or node_func_result_type else ""

        if ret is not None:
            if ret.startswith("std::process::exit("):
                unwrap = ""
            return f"{ret}{unwrap}"

        # Check if some args need to be passed by reference
        ref_args: list[str] = []
        fndef_args = getattr(fndef, "args", None)
        if fndef and fndef_args is not None:
            for varg, fnarg, node_arg in zip(
                vargs, fndef_args.args, node.args
            ):
                if is_reference(fnarg) and not is_reference(node_arg):
                    ref_args.append(f"&{varg}")
                elif not is_reference(fnarg) and is_reference(node_arg):
                    ref_args.append(f"*{varg}")
                else:
                    ref_args.append(varg)
        else:
            ref_args = vargs

        args = ", ".join(ref_args)

        return f"{fname}({args}){unwrap}"

    def visit_For(self, node: ast.For) -> str:
        target = self.visit(node.target)
        if isinstance(node.iter, ast.List):
            # Optimize: use slice reference for list literals in loops
            # to avoid clippy::useless_vec
            elements = [self.visit(e) for e in node.iter.elts]
            it = f"&[{', '.join(elements)}]"
        else:
            it = self.visit(node.iter)

        buf: list[str] = [f"for {target} in {it} {{"]
        buf.extend([self.visit(c) for c in node.body])
        buf.append("}")
        return "\n".join(buf)

    def render_bytes(self, value: bytes) -> str:
        # Rust: bytes literal format b"escaped"
        bytes_str = value
        bytes_str = bytes_str.replace(b'"', b'\\"')
        return 'b"' + bytes_str.decode("ascii", "backslashreplace") + '"'

    def visit_Compare(self, node: ast.Compare) -> str:
        left = self.visit(node.left)
        right_node = node.comparators[0]
        right = self.visit(right_node)

        # Fix for clippy::comparison_to_empty
        if isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            is_empty_check = False
            if (isinstance(right_node, ast.Constant) and getattr(right_node, "value", None) == "") or \
               (isinstance(right_node, ast.List) and not getattr(right_node, "elts", [])) or \
               (isinstance(right_node, ast.Dict) and not getattr(right_node, "keys", [])):
                is_empty_check = True

            if is_empty_check:
                op = "!" if isinstance(node.ops[0], ast.NotEq) else ""
                return f"{op}{left}.is_empty()"

        node_comparators = node.comparators
        if node_comparators:
            # FIX: Safely extract annotation instead of assuming it exists
            comp_annotation = self.meta(node_comparators[0]).annotation
            if comp_annotation:
                self.generic_typename_from_annotation(node.comparators[0])
                value_type = self.meta(comp_annotation).generic_container_type
                if value_type and value_type[0] == "Dict":
                    right += ".keys()"

        cmpop = "contains"
        left = f"&{left}"
        if right.endswith(".keys()"):
            right = right[:-7]  # remove the .keys()
            cmpop = "contains_key"
        elif right.endswith(".values()"):
            if isinstance(node.ops[0], ast.In):
                return f"{right}.any(|x| x == {left})"
            elif isinstance(node.ops[0], ast.NotIn):
                return f"{right}.all(|x| x != {left})"

        if isinstance(node.ops[0], ast.In):
            return f"{right}.{cmpop}({left})"
        elif isinstance(node.ops[0], ast.NotIn):
            return f"!{right}.{cmpop}({left})"

        return super().visit_Compare(node)

    def visit_Name(self, node: ast.Name) -> str:
        if node.id == "None":
            return "None"
        else:
            ret = super().visit_Name(node)
            definition = find_variable_definition(get_scopes(node), node.id)
            if (
                definition
                and definition != node
                and self.meta(definition).needs_dereference
            ):
                return f"*{ret}"
            return ret

    def visit_If(self, node: ast.If, use_parens: bool = False) -> str:
        # Gather variable identifiers defined
        # in the current scope's body and or_else
        node_meta = self.meta(node)
        body_vars = {
            vid for v in (node_meta.body_vars or []) if (vid := get_id(v)) is not None
        }
        or_else_vars = {
            vid for v in (node_meta.orelse_vars or []) if (vid := get_id(v)) is not None
        }

        # Find common variables that are defined in both branches
        common_vars: set[str] = body_vars.intersection(or_else_vars)
        node_meta.common_vars = common_vars

        # Prepare variable declarations for common variables
        var_definitions: list[str] = []
        for each_var in common_vars:
            definition = find_variable_definition(get_scopes(node), each_var)

            if definition is None:
                # Fallback to default type if definition isn't found in AST
                var_definitions.append(f"let mut {each_var};\n")
                continue

            var_type = self.typename_from_annotation(definition)
            if var_type == self._default_type:
                var_definitions.append(f"let mut {each_var};\n")
            else:
                var_definitions.append(f"let mut {each_var}: {var_type};\n")
            # Declare variable

        # Convert the variable definitions to a string
        var_definitions_str = "".join(var_definitions)

        # Get the generated body for the if statement
        body_code = "".join(self.visit(stmt) for stmt in node.body)
        or_else_code = "".join(self.visit(stmt) for stmt in node.orelse)

        # Check if the test condition should have parentheses
        if use_parens:
            condition_str = f"({self.visit(node.test)})"
        else:
            condition_str = self.visit(node.test)

        # Construct the Rust if statement and its branches
        if_statement = (
            f"{var_definitions_str} if {condition_str} {{\n{body_code}}}\n"
        )
        if node.orelse:
            if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                elif_code = self.visit(node.orelse[0])
                if_statement += f"else {elif_code}"
            else:
                or_else_code = "".join(self.visit(stmt) for stmt in node.orelse)
                if_statement += f"else {{\n{or_else_code}}}\n"

        return if_statement

    def visit_While(self, node: ast.While, use_parens: bool = False) -> str:
        test = self.visit(node.test)
        if test == "true":
            body = [self.visit(n) for n in node.body]
            body_str = "\n".join(body)
            return f"loop {{\n{body_str}\n}}\n"
        return super().visit_While(node, use_parens=False)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> str:
        if isinstance(node.op, ast.USub):
            # if isinstance(node.operand, (ast.Call, ast.Num)):
            if isinstance(node.operand, ast.Call) or is_number(node.operand):
                # Shortcut if parenthesis are not needed
                return f"-{self.visit(node.operand)}"
            else:
                return f"-({self.visit(node.operand)})"
        else:
            return super().visit_UnaryOp(node)

    def visit_BinOp(self, node: ast.BinOp) -> str:
        if (
            isinstance(node.left, ast.List)
            and isinstance(node.op, ast.Mult)
            and is_number(node.right)
            # WAS:  and isinstance(node.right, ast.Num)
        ):
            elt, n = self.visit(node.left.elts[0]), self.visit(node.right)
            return f"vec![{elt};{n}]"
        else:
            return super().visit_BinOp(node)

    def visit_sealed_class(self, node: ast.ClassDef) -> str:
        variants: list[str] = []
        accessors: list[str] = []
        tag_checkers: list[str] = []
        camel_node_name = camel_case(node.name)
        node_meta = self.meta(node)
        node_meta_class_assignments = node_meta.class_assignments or {
            None: None
        }

        for member, _ in node_meta_class_assignments.items():
            member_id = get_id(member)
            if not member_id:  # Guard against None or empty strings
                continue

            camel_member_id = camel_case(member_id)
            lower_member_id = member_id.lower()

            decls = node_meta.declarations_with_defaults or {}
            typename_val: Sequence[object] | None = decls.get(member_id)

            typename_str: str
            if typename_val is None:
                typename_str = ""
                variants.append(f"{member_id},")
            else:  # typename_val is not None in this branch
                if not isinstance(typename_val, str):
                    zero_indexed_typename: object = typename_val[0]

                    if zero_indexed_typename in {None, ""}:
                        typename_str = ""
                    else:
                        typename_str = str(zero_indexed_typename)
                else:
                    typename_str = str(typename_val)

                variants.append(f"{member_id}({typename_str}),")

            tag_check = textwrap.dedent(f"""\
                        fn is_{lower_member_id}(&self) -> bool {{
                            matches!(*self, {camel_node_name}::{camel_member_id}(_))
                        }}""")
            tag_checkers.append(tag_check)

            # Only generate an accessor if there is an inner associated value
            if typename_str:
                accessor = textwrap.dedent(f"""\
                            fn {lower_member_id}(&self) -> Option<&{typename_str}> {{
                                if let {camel_node_name}::{camel_member_id}(val) = self {{
                                    Some(val)
                                }} else {{
                                    None
                                }}
                            }}""")
                accessors.append(accessor)

        body_str = "\n".join(variants)
        impl_str = "\n".join(accessors) + "\n" + "\n".join(tag_checkers)
        return (
            f"enum {camel_node_name} {{ {body_str} }}\n\n"
            f"impl {camel_node_name} {{ {impl_str} }}\n\n"
        )

    def visit_ClassDef(self, node: ast.ClassDef) -> str:
        docstring = self.render_docstring(node)
        self._prepare_class_metadata(node)

        if (ret := self._dispatch_class(node)):
            return ret

        if (ret := super().visit_ClassDef(node)) not in {None, ""}:
            return ret

        decorators = [get_id(d) for d in node.decorator_list]
        if "sealed" in decorators:
            # TODO: handle cases where sealed is stacked with other decorators
            return self.visit_sealed_class(node)

        fields: list[str] = []
        index = 0
        declarations = self.meta(node).declarations or {}
        for declaration, typename in declarations.items():
            if typename in {None, ""}:
                typename = f"ST{index}"
                index += 1
            fields.append(f"pub {declaration}: {typename},")

        extension = "#[pyclass]\n" if self._extension else ""
        fields_joined = "\n".join(fields)
        struct_def = f"{docstring}pub struct {node.name} {{\n{fields_joined}\n}}\n\n"
        impl_extension = "#[pymethods]\n" if self._extension else ""
        impl_def = f"{impl_extension}impl {node.name} {{\n"
        # FIX: Filter None values from visit() results, as not all statements generate code
        body = [self.visit(b) for b in node.body]
        body_filtered = [stmt for stmt in body if stmt not in {None, ""}]
        body_joined = "\n".join(body_filtered)
        return f"{extension}{struct_def}{impl_def}{body_joined} \n}}"

    def visit_IntEnum(self, node: ast.ClassDef) -> str:
        enum_fields = self._prepare_enum_fields(node, auto_style="auto()")
        fields = [f"{member}," if val == "auto()" else f"{member} = {val}," for member, val in enum_fields]
        fields_joined = "\n".join(fields)
        return (
            f"#[derive(Clone, Eq, Hash, PartialEq)]\n"
            f"pub enum {node.name} {{\n{fields_joined}\n}}\n\n"
        )

    def visit_StrEnum(self, node: ast.ClassDef) -> str:
        self._usings.add("strum")
        self._usings.add("strum_macros::{Display, EnumString, VariantNames}")
        fields: list[str] = []
        node_class_assignments = self.meta(node).class_assignments or {}

        for member, var in node_class_assignments.items():
            var_str = self.visit(var)
            if var_str == "auto()":
                fields.append(f"{member},")
            else:
                fields.append(f"#[strum(serialize = {var_str})]{member},")
        fields_joined = "\n".join(fields)

        return (
            f"#[derive(Clone, Debug, Display, EnumString, VariantNames, Eq, Hash, PartialEq)]\n"
            f"pub enum {node.name} {{\n{fields_joined}\n}}\n\n"
        )

    def visit_IntFlag(self, node: ast.ClassDef) -> str:
        self._usings.add("flagset::flags")
        self._usings.add("std::os::raw::c_int")
        fields: list[str] = []
        node_class_assignments: dict[str, ast.AST]
        node_class_assignments = self.meta(node).class_assignments or {}

        for member, var in node_class_assignments.items():
            var_str = self.visit(var)
            if var_str == "auto()":
                fields.append(f"{member},")
            else:
                fields.append(f"{member} = {var_str},")
        fields_joined = "\n".join(["    " * 2 + f for f in fields])
        return f"flags! {{\n    pub enum {node.name}: c_int {{\n{fields_joined}\n    }}\n}}\n\n"

    def _import(self, name: str) -> str:
        if name not in self._rust_ignored_module_set:
            self._usings.add(name)
        return ""

    def _import_from(
            self,
            module_name: str,
            names: Sequence[str],
            level: int = 0,
    ) -> str:
        if module_name in self._rust_ignored_module_set:
            return ""
        if level > 0:
            self._rust_mods.add(module_name)
        else:
            self._usings.add(module_name)

        res = []
        standard_names = []
        for name in names:
            lookup = f"{module_name}.{name}"
            if lookup in MODULE_DISPATCH_TABLE:
                rust_use = MODULE_DISPATCH_TABLE[lookup]
                res.append(f"use {rust_use};")
            else:
                standard_names.append(name)

        if standard_names:
            mod_path = self._traits.format_import_path(module_name)
            if len(standard_names) == 1:
                res.append(f"use {mod_path}::{standard_names[0]};")
            else:
                res.append(f"use {mod_path}::{{{', '.join(standard_names)}}};")

        return "\n".join(res)

    def visit_List(self, node: ast.List) -> str:
        self._usings.add("std::collections")
        if len(node.elts) > 0:
            elements = [self.visit(e) for e in node.elts]
            elements_str = ", ".join(elements)
            return f"vec![{elements_str}]"

        else:
            return "vec![]"

    def visit_Dict(self, node: ast.Dict) -> str:
        self._usings.add("std::collections::HashMap")
        if len(node.keys) > 0:
            self._usings.add("std::collections::HashMap")
            kv_string: list[str] = []
            for i in range(len(node.keys)):
                # we hit this case when using d1 = {..., **d2}
                # The generated code isn't quite right,
                # but it fixes a test error
                key = self.visit(node.keys[i]) if node.keys[i] else "_"
                value = self.visit(node.values[i])
                kv_string.append(f"({key}, {value})")
            kv_string_joined = ", ".join(kv_string)
            return f"[{kv_string_joined}].iter().cloned().collect::<HashMap<_,_>>()"
        else:
            return "HashMap::new()"

    @staticmethod
    def _cast(name: str, to: str) -> str:
        if name == to or name.endswith(f" as {to}"):
            return name
        return f"{name} as {to}"

    def visit_Subscript(self, node: ast.Subscript) -> str:
        value = self.visit(node.value)
        index = self.visit(node.slice)
        if hasattr(node, "is_annotation"):
            if value in self._container_type_map:
                self._usings.add("std::collections")
                value = self._container_type_map[value]
            if value == "Tuple":
                return f"({index})"
            return f"{value}<{index}>"
        # TODO: optimize this.
        #  We need to compute value_type once per definition
        self.generic_typename_from_annotation(node.value)

        node_value_annotation = self.meta(node.value).annotation
        node_value_meta = self.meta(node.value)
        value_type: tuple[str, str] | None
        if node_value_annotation is not None:
            value_type = node_value_meta.generic_container_type
            is_list_ = value_type is not None and value_type[0] == "List"
            index_typename: str | None

            if is_list_:
                index_typename = get_inferred_rust_type(self.slice_value(node))
                if index_typename != "u64" and index_typename != "usize":
                    index = self._cast(index, "usize")

            is_dict = value_type is not None and value_type[0] == "Dict"

            if is_dict:
                value_type = node_value_meta.container_type
                index_typename = get_inferred_rust_type(self.slice_value(node))
                # FIX: In Rust, indexing a HashMap with a string or complex key
                # usually requires a reference to avoid moving ownership of the key.
                if value_type and index_typename == value_type[1][0]:
                    # Check if the key type is one that typically requires a borrow
                    if index_typename in {
                        "String",
                        "Vec",
                        "HashMap",
                        "HashSet",
                    }:
                        index = "&" + index

        return f"{value}[{index}]"

    # def visit_Index(self, node: ast.Index) -> str:
    #     return self.visit(node.value)

    def visit_Slice(self, node: ast.Slice) -> str:
        lower = ""
        if node.lower:
            lower = self.visit(getattr(node, "lower"))
        upper = ""
        if node.upper:
            upper = self.visit(getattr(node, "upper"))

        return f"{lower}..{upper}"

    def visit_Tuple(self, node: ast.Tuple) -> str:
        elts = [str(self.visit(e)) for e in node.elts]
        elts_joined = ", ".join(elts)
        if hasattr(node, "is_annotation"):
            return elts_joined
        return f"({elts_joined})"

    def visit_Assert(self, node: ast.Assert) -> str:
        return f"assert!({self.visit(node.test)});"

    def _compute_kw(self, node: ast.AST, target: ast.AST) -> str:
        kw = "let"
        mut = is_mutable(get_scopes(node), get_id(target))
        if is_global(node) or self.meta(node).class_assignment:
            # Note that static are not really supported,
            # as modifying them requires adding
            # "unsafe" blocks, which pyrs does not do.
            kw = "pub static" if mut else "pub const"
        elif mut:
            kw = "let mut"
        return kw

    def visit_AnnAssign(self, node: ast.AnnAssign) -> str:
        target = self.visit(node.target)
        type_str = self.generic_typename_from_type_node(node.annotation)
        val = self.visit(node.value) if node.value is not None else None
        kw = self._compute_kw(node, node.target)
        return f"{kw} {target}: {type_str} = {val};"

    def _needs_cast(self, left: ast.AST, right: ast.AST) -> bool:
        if self.meta(left).annotation is None or self.meta(right).annotation is None:
            return False
        left_type = self.typename_from_annotation(left)
        # populate right.rust_annotation
        get_inferred_rust_type(right)
        right_type = self.typename_from_annotation(right)
        return left_type != right_type and left_type != self._default_type

    @staticmethod
    def _assign_cast(
        value_str: str,
        cast_to: str,
        python_annotation: ast.AST | None,
        rust_annotation: ast.AST | None,
    ) -> str:
        # python/rust annotations provided to customize the cast
        # if necessary
        if value_str == cast_to or value_str.endswith(f" as {cast_to}"):
            return value_str
        return f"{value_str} as {cast_to}"

    def visit_AugAssign(self, node: ast.AugAssign) -> str:
        target = node.target
        target_str = self.visit(node.target)
        op = self.visit(node.op)
        value = self.visit(node.value)

        needs_cast = self._needs_cast(target, node.value)
        if needs_cast:
            # FIX: Safely resolve typing union to a string
            target_type_raw = self.typename_from_annotation(target)
            if isinstance(target_type_raw, list) and target_type_raw:
                target_type = str(target_type_raw[0])
            else:
                target_type = (
                    str(target_type_raw)
                    if target_type_raw
                    else self._default_type
                )

            value = self._assign_cast(
                value,
                target_type,
                self.meta(target).annotation,
                getattr(node.value, "rust_annotation", None),
            )
        return f"{target_str} {op}= {value};"

    def _visit_AssignOne(self, node: ast.AST, target: ast.AST) -> str:
        """Handle a single assignment target in an assignment statement.
        This method is called by visit_Assign for each target in node.targets.
        """
        # Determine if we need `let`, `let mut`, `pub const`, or `pub static`
        kw = self._compute_kw(node, target)
        scopes = get_scopes(node)

        def _resolve_type(t: list[str] | str | UninferableType | None) -> str:
            """Helper: Mypy annotations sometimes return lists or None instead of a raw string.
            This safely flattens them to a usable Rust type string.
            """
            if isinstance(t, list) and t:
                return str(t[0])
            elif isinstance(t, str):
                return t
            else:
                return self._default_type

        value_node = getattr(node, "value", None)
        value = self.visit(value_node) if value_node is not None else ""

        # Edge Case: If the target is a common variable initialized conditionally
        # across different branches of an if/else, we assign it without a `let` binding.
        if scopes and isinstance(scopes[-1], ast.If):
            outer_if = scopes[-1]
            target_id = self.visit(target)
            if target_id in (self.meta(outer_if).common_vars or set()):
                return f"{target_id} = {value};"

        match target:
            case ast.Subscript() | ast.Attribute():
                # Updating an existing container element or object attribute
                # (e.g., `arr[0] = 1` or `obj.val = 2`).
                # No declaration keyword needed.
                target_str = self.visit(target)
                if value in {None, ""}:
                    value = "None"
                return f"{target_str} = {value};"

            case ast.Name():
                target_id = get_id(target) or ""
                definition = find_previous_variable_definition(
                    scopes, target_id, node
                )

                # 1. Variable Reassignment
                # If defined previously in this scope, we update the existing variable
                # rather than shadowing it with a new `let` binding.
                if definition is not None and defined_before(definition, node):
                    needs_cast = self._needs_cast(target, value_node) if value_node is not None else False
                    target_str = self.visit(target)
                    if needs_cast and value_node is not None:
                        target_type = _resolve_type(
                            self.typename_from_annotation(target)
                        )
                        value = self._assign_cast(
                            value,
                            target_type,
                            self.meta(target).annotation,
                            self.meta(value_node).extras.get("rust_annotation"),
                        )
                    return f"{target_str} = {value};"

                # 2. Public Global List
                # Rust does not allow dynamic heap allocations (like `Vec`)
                # in standard `static` or `const` globals.
                # We must map them to fixed-size array references.
                elif isinstance(value_node, ast.List) and kw.startswith(
                    "pub "
                ):
                    count = len(value_node.elts)
                    target_str = self.visit(target)
                    self.typename_from_annotation(value_node)

                    if value.startswith("vec!"):
                        value = value.replace("vec!", "&")

                    element_type: str | None = self._default_type
                    container_val = self.meta(value_node).container_type
                    if container_val is not None:
                        element_type = (
                            container_val[1] if container_val else None
                        )

                    return f"{kw} {target_str}: &[{element_type}; {count}] = {value};"

                # 3. Public Global Set
                # For heap-allocated collections like HashSets in the global scope,
                # we wrap them in the `lazy_static` macro.
                elif isinstance(value_node, ast.Set) and kw.startswith("pub "):
                    target_str = self.visit(target)
                    typename = _resolve_type(
                        self.typename_from_annotation(value_node)
                    )

                    self._usings.add("lazy_static::lazy_static")
                    if "str" in typename and "'static" in typename:
                        typename = typename.replace("'static str", "&str")

                    return (
                        f"lazy_static! {{\n"
                        f"    pub static ref {target_str}: {typename} = {value};\n"
                        f"}}"
                    )

                # 4. Public Global Dictionary
                # Similarly requires `lazy_static` for HashMap allocation.
                elif isinstance(value_node, ast.Dict) and kw.startswith(
                    "pub "
                ):
                    target_str = self.visit(target)
                    typename = _resolve_type(
                        self.typename_from_annotation(value_node)
                    )
                    self._usings.add("lazy_static::lazy_static")

                    # Initialize defaults BEFORE any branching
                    key_typename = self._default_type
                    value_typename = self._default_type
                    # Safely extract container_type
                    # (may it be None, str, or tuple/list)

                    container_val = self.meta(value_node).container_type
                    if container_val is not None:
                        # element_type = container_val[1] if container_val else None

                        if isinstance(container_val, (tuple, list)):
                            try:
                                if len(container_val) >= 1:
                                    key_typename = str(container_val[0])
                                if len(container_val) >= 2:
                                    value_typename = str(container_val[1])
                            except (TypeError, IndexError):
                                # Fall through with defaults
                                pass

                    if key_typename == "&str":
                        # Explicit 'static is redundant in static/const context
                        # (clippy::redundant_static_lifetimes)
                        key_typename = "&str"
                    if value_typename == "&str":
                        value_typename = "&str"

                    typename = f"{key_typename}, {value_typename}"

                    return (
                        f"lazy_static! {{\n"
                        f"    pub static ref {target_str}: "
                        f"HashMap<{typename}> = {value};\n"
                        f"}}"
                    )

                # 5. Standard Variable Declaration
                # The typical `let x: Type = Value;` flow.
                else:
                    typename = _resolve_type(
                        self.typename_from_annotation(target)
                    )

                    needs_cast = self._needs_cast(target, value_node) if value_node else False
                    target_str = self.visit(target)

                    if needs_cast and value_node:
                        value = self._assign_cast(
                            value,
                            typename,
                            self.meta(target).annotation,
                            self.meta(value_node).annotation,
                        )

                    # Prepend references for mutable borrows in container types
                    if value_node and self.meta(value_node).container_type is not None:
                        mut = "mut " if is_mutable(scopes, target_str) else ""
                        typename = f"&{mut}{typename}"
                        value = f"&{mut}{value}"

                    optional_typename = (
                        f": {typename}"
                        if typename != self._default_type
                        else ""
                    )
                    return f"{kw} {target_str}{optional_typename} = {value};"

            case _:
                # Fallback for unexpected AST target structures
                target_str = self.visit(target)
                node_value = getattr(node, "value", None)
                value = self.visit(node_value) if node_value is not None else ""
                return f"{kw} {target_str} = {value};"

    def visit_Delete(self, node: ast.Delete) -> str:
        target = node.targets[0]
        target_str = self.visit(target)
        return f"drop({target_str});"

    def visit_Raise(self, node: ast.Raise) -> str:
        if node.exc is not None:
            return f"raise!({self.visit(node.exc)}); //unsupported"
        # This handles the case where `raise` is used without
        # specifying the exception.
        return "raise!(); //unsupported"

    def visit_Await(self, node: ast.Await) -> str:
        value = self.visit(node.value)
        return f"{value}.await"

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> str:
        return self.visit_FunctionDef(node, async_prefix="async ")

    def visit_Yield(self, node: ast.Yield) -> str:
        self._features.add("generators")
        self._features.add("generator_trait")
        self._usings.add("std::ops::Generator")
        self._usings.add("std::ops::GeneratorState")
        if node.value is not None:
            value = self.visit(node.value)
            return f"yield {value};"
        else:
            return "yield None;"

    def visit_Print(self, node: ast.Call) -> str:
        buf: list[str] = []
        node_values = getattr(node, "values", getattr(node, "args", []))
        for n in node_values:
            value = self.visit(n)
            buf.append(f'println!("{{:?}}", {value});')
        return "\n".join(buf)

    def visit_GeneratorExp(self, node: ast.GeneratorExp | ast.ListComp) -> str:
        """
        Transpile Python generator expressions and list comprehensions to Rust.

        This maps the generator to a Rust iterator chain:
        python: [x * 2 for x in items if x > 0]
        rust:   items.iter().cloned().filter(|&x| x > 0).map(|x| x * 2).collect::<Vec<_>>()
        """
        # We assume the first generator for basic support
        generator: ast.comprehension = node.generators[0]

        # 1. Visit core components
        elt: str = self.visit(node.elt)
        target: str = self.visit(generator.target)
        # this_iter is the transpiled string representation of the iterable
        this_iter: str = self.visit(generator.iter)

        # 2. Determine if we are iterating over a 'range' object
        # We check if the iterator is a function call named 'range'
        is_range = False
        if isinstance(generator.iter, ast.Call):
            # Safe access to func.id or attribute name via get_id
            func_id = get_id(generator.iter.func)
            if func_id and "range" in func_id:
                is_range = True

        # 3. Rust-specific iterator adjustment
        # Ranges and dict views (keys/values) in Rust are already iterators
        # or handled specifically.
        # For other collections (like Vec), we usually need to call .iter()
        is_dict_view = this_iter.endswith("keys()") or this_iter.endswith(
            "values()"
        )
        if not is_dict_view and not is_range:
            this_iter += ".iter()"

        # 4. Build the iterator pipeline
        # Map is added only if it's not an identity mapping
        map_str = f".map(|{target}| {elt})"
        if target == elt:
            map_str = ""

        # Filter is added only if there is an 'if' condition
        filter_str = ""
        if generator.ifs:
            # We take the first condition. Note: Rust filter often
            # needs .cloned() if the iterator returns references.
            condition = self.visit(generator.ifs[0])
            filter_str = f".cloned().filter(|&{target}| {condition})"

        # 5. Final assembly
        # In Rust, generators are lazy, but bw usually
        # collects them into a Vec
        return f"{this_iter}{filter_str}{map_str}.collect::<Vec<_>>()"

    def visit_ListComp(self, node: ast.ListComp) -> str:
        return self.visit_GeneratorExp(node)  # right now they are the same

    def visit_Global(self, node: ast.Global) -> str:
        names_str = ", ".join(node.names)
        return f"//global {names_str}"

    def visit_Starred(self, node: ast.Starred) -> str:
        return f"starred!({self.visit(node.value)})/*unsupported*/"

    def visit_Set(self, node: ast.Set) -> str:
        self._usings.add("std::collections::HashSet")
        elts: list[str] = []
        for i in range(len(node.elts)):
            elt = self.visit(node.elts[i])
            elts.append(elt)

        if elts:
            elts_joined = ", ".join(elts)
            return f"[{elts_joined}].iter().cloned().collect::<HashSet<_>>()"
        else:
            return "HashSet::new()"

    def visit_IfExp(self, node: ast.IfExp) -> str:
        body = self.visit(node.body)
        or_else = self.visit(node.orelse)
        test = self.visit(node.test)
        return f"if {test} {{ {body} }} else {{ {or_else} }}"

    def visit_Try(
        self, node: ast.Try, finally_body: list[ast.stmt] | None = None
    ) -> str:
        super().visit_Try(node, finally_body)
        self._features.add("try_blocks")
        buf = ["let result: Result<_, std::error::Error> = try { "]
        body = "\n".join([self.visit(n) for n in node.body])
        buf.append(body)
        buf.append("};")

        for handler in node.handlers:
            buf.append("//" + self.visit(handler))

        if finally_body:
            # FIX: finally_body is a list of statements. We must iterate over them
            # to visit each AST node properly rather than crashing self.visit().
            finally_statements = "\n".join(
                [self.visit(stmt) for stmt in finally_body if stmt is not None]
            )
            buf.append("//" + finally_statements)

        return "\n".join(buf)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> str:
        return "unsupported exception handler"

    def visit_Match(self, node: ast.Match) -> str:
        """
        Transpiles Python 3.10+ 'match' statement to Rust 'match' expression.

        Args:
            node (ast.Match): The match node containing subject and cases.

        Returns:
            str: Rust match block with all branches.
        """
        subject = self.visit(node.subject)
        cases = "\n".join([self.visit(c) for c in node.cases])
        return f"match {subject} {{\n{cases}\n}}"

    def visit_match_case(self, node: ast.match_case) -> str:
        """
        Transpiles an individual case branch of a match statement.

        Args:
            node (ast.match_case): A single pattern match and its body.

        Returns:
            str: Indented Rust match arm (pattern => { body }).
        """
        pattern = self.visit(node.pattern)
        body = "\n".join([self.visit(s) for s in node.body])
        body_indented = self.do_indent(body)
        return self.do_indent(f"{pattern} => {{\n{body_indented}\n}},")

    def visit_MatchValue(self, node: ast.MatchValue) -> str:
        """
        Extracts a literal value pattern for a match branch.
        """
        return self.visit(node.value)

    def visit_MatchAs(self, node: ast.MatchAs) -> str:
        """
        Handles name-binding patterns or wildcards in match arms.
        Mapped to '_' for wildcard or the identifier name.
        """
        return node.name or "_"
