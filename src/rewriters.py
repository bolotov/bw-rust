import ast

from bw.ast_helpers import (
    get_scopes,
    find_variable_definition,
    ensure_node_meta,
)
from bw.inference import is_reference


class RustLoopIndexRewriter(ast.NodeTransformer):
    def __init__(self, transpiler):
        super().__init__()
        self.transpiler = transpiler

    def visit_For(self, node: ast.For) -> ast.For:
        node_iter_id: str | None = getattr(node.iter, "id", None)
        if node_iter_id is not None:
            node_scopes = get_scopes(node)
            definition = find_variable_definition(node_scopes, node_iter_id)

            if definition is not None and is_reference(definition):
                self.transpiler.meta(node.target).needs_dereference = True

        return node


class RustNoneCompareRewriter(ast.NodeTransformer):
    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        # 1. Handle "x is None" / "x == None" -> x.is_none()
        # 2. Handle "x is not None" / "x != None" -> x.is_some()
        right = node.comparators[0]
        if isinstance(right, ast.Constant) and right.value is None:
            if isinstance(node.ops[0], (ast.Eq, ast.Is)):
                return ast.Call(
                    func=ast.Attribute(
                        value=node.left, attr="is_none", ctx=ast.Load()
                    ),
                    args=[],
                    keywords=[],
                )
            elif isinstance(node.ops[0], (ast.NotEq, ast.IsNot)):
                return ast.Call(
                    func=ast.Attribute(
                        value=node.left, attr="is_some", ctx=ast.Load()
                    ),
                    args=[],
                    keywords=[],
                )
        return node


class RustStringJoinRewriter(ast.NodeTransformer):
    def __init__(self, transpiler):
        super().__init__()
        self.transpiler = transpiler

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "join":
            node_func_value_value: str | None = getattr(
                node.func.value, "value", None
            )
            if node_func_value_value is not None:
                new_call = ast.Call(
                    ast.Attribute(
                        value=node.args[0], attr=node.func.attr, ctx=ast.Load()
                    ),
                    args=[node.func.value],
                    keywords=[],
                )
                new_call.lineno = node.lineno
                new_call.col_offset = node.col_offset
                new_call_scopes = get_scopes(node)
                self.transpiler.meta(new_call).scopes = new_call_scopes
                self.transpiler.meta(new_call.func).scopes = new_call_scopes
                ast.fix_missing_locations(new_call)
                return new_call
        return node
