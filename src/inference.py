import ast

from bw.ast_utils import get_id
from bw.ast_helpers import get_scopes, ensure_node_meta
from bw.ast_predicates import is_mutable
from bw.clike import resolve_identifier
from bw.inference import (
    InferTypesTransformer,
    LanguageInferenceBase,
    is_reference,
    get_type_info,
)
from .type_maps import (
    TYPE_MAP,
    CONTAINER_TYPE_MAP,
    WIDTH_RANK,
    EXTENSION_TYPE_MAP,
)


class RustInference(LanguageInferenceBase):
    TYPE_MAP = TYPE_MAP
    CONTAINER_TYPE_MAP = CONTAINER_TYPE_MAP
    WIDTH_RANK = WIDTH_RANK
    EXTENSION_TYPE_MAP = EXTENSION_TYPE_MAP

    @classmethod
    def extension_map_type(
            cls,
            typename: str,
            return_type: bool = False,
    ) -> str:
        """Map a typename to its Rust PyO3 extension type."""
        if typename == "_":
            return "&PyAny"

        # FIX: Changed from `typename not in [None, ""]` which
        # swallowed non-empty type targets and
        # made `PyResult<String>` completely dead code.
        # Now only maps empty/unit returns to unit.
        if typename in [None, "", "None"] and return_type:
            return "PyResult<()>"

        # Resolve typename string to actual Python type object
        typeclass = resolve_identifier(typename, default_type=None)

        # Only use typeclass as dict key if it's actually a type object
        if isinstance(typeclass, type):
            # Check extension type map first
            if typeclass in cls.EXTENSION_TYPE_MAP:
                if return_type and typeclass == str:
                    return "PyResult<String>"
                else:
                    return cls.EXTENSION_TYPE_MAP[typeclass]

            # Check base type map
            if typeclass in cls.TYPE_MAP:
                result = cls.TYPE_MAP[typeclass]
                if return_type:
                    return f"PyResult<{result}>"
                return result

        # Fallback: use typename as-is for built-in type strings
        if return_type:
            return f"PyResult<{typename}>"
        return typename

    @classmethod
    def map_type(
        cls, typename: str, extension: bool = False, return_type: bool = False
    ) -> str:
        if extension:
            return cls.extension_map_type(typename, return_type)
        return super().map_type(typename)


def map_type(
    typename: str, extension: bool = False, return_type: bool = False
) -> str:
    return RustInference.map_type(typename, extension, return_type)


def get_inferred_rust_type(node: ast.AST) -> str | None:
    return RustInference.get_inferred_language_type(node)


def is_rust_reference(node: ast.AST) -> bool:
    if not is_reference(node):
        return False
    if isinstance(node, ast.Call):
        node_scopes = get_scopes(node)
        node_func_id: str | None = get_id(node.func)

        # Functions with untrackable names should fall back to returning owned
        # values rather than generating unsafe borrows.
        if node_func_id in {"", None} or node_scopes in {"", None}:
            return False

        # Avoid assuming list has '.find()' by handling standard tracking
        # extensions or custom objects safely
        if hasattr(node_scopes, "find"):
            definition = node_scopes.find(node_func_id)
        else:
            # Fallback for standard list representation if applicable
            definition = next(
                (
                    s
                    for s in node_scopes
                    if getattr(s, "name", None) == node_func_id
                ),
                None,
            )

        needs_reference = (
            ensure_node_meta(definition).return_needs_reference
            if definition is not None
            else True
        )
        return needs_reference
    return True


class InferRustTypesTransformer(InferTypesTransformer):
    """
    Implements rust type inference logic as opposed
    to python type inference logic
    """

    def __init__(self, extension: bool = False) -> None:
        super().__init__()
        self._extension = extension

    def handle_overflow(
        self, op: ast.operator, left_id: str | None, right_id: str | None
    ) -> str:
        res = super().handle_overflow(
            op,
            left_id if left_id is not None else "",
            right_id if right_id is not None else "",
        )
        if self._extension:
            ret = RustInference.extension_map_type(res)
        else:
            ret = RustInference.map_type(res)
        return ret

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        super().visit_BinOp(node)  # Run base Python inference rules first

        left_id, _ = get_type_info(node.left)
        right_id, _ = get_type_info(node.right)

        if left_id is None and right_id is not None:
            self.meta(node).result_type = map_type(right_id)
            return node

        if right_id is None and left_id is not None:
            self.meta(node).result_type = map_type(left_id)
            return node

        if right_id is None and left_id is None:
            return node

        # Both operands are annotated.
        assert left_id is not None and right_id is not None

        # Only call handle_overflow for numeric types
        if (left_id in self.FIXED_WIDTH_INTS_NAME or left_id == "float") and \
           (right_id in self.FIXED_WIDTH_INTS_NAME or right_id == "float"):
            ret = self.handle_overflow(node.op, left_id, right_id)
            self.meta(node).result_type = ret
        
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.meta(node).no_return = True
        self.meta(node).is_python_result = self._extension
        self.generic_visit(node)
        return node

    def visit_Return(self, node: ast.Return) -> ast.AST:
        self.generic_visit(node)
        fn_def = None
        node_scopes = get_scopes(node) or []
        for scope in node_scopes:
            if isinstance(scope, ast.FunctionDef):
                fn_def = scope
                break
        if fn_def:
            self.meta(fn_def).no_return = False

        if node.value and fn_def and getattr(fn_def, "returns", None):
            if is_reference(node.value):
                mut = is_mutable(node_scopes, get_id(node.value))
                self.meta(fn_def.returns).needs_reference = not mut
                self.meta(fn_def).return_needs_reference = self.meta(
                    fn_def.returns
                ).needs_reference
        return node


def infer_rust_types(node: ast.AST) -> ast.AST:
    # Extension logic moved inside to satisfy Transformer protocol
    extension = getattr(node, "is_extension", False)
    visitor = InferRustTypesTransformer(extension)
    visitor.visit(node)
    return node
