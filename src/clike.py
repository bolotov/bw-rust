import ast

from .inference import is_rust_reference
from bw.clike import CommonTranspiler
from bw.inference import get_type_info
from bw.node_metadata import LifeTime
from bw.uninferable import resolve_type_str
from .keywords import KEYWORDS
from .symbols import SYMBOLS
from .type_maps import (
    CONTAINER_TYPE_MAP,
    RANK_TO_TYPE,
    TYPE_MAP,
    WIDTH_RANK,
)


class RustTranspilerBase(CommonTranspiler):
    _type_map = TYPE_MAP
    _container_type_map = CONTAINER_TYPE_MAP
    _symbols = SYMBOLS

    def __init__(self):
        super().__init__()
        self._keywords = KEYWORDS

    def _map_type(
            self,
            typename: str | None,
            lifetime=LifeTime.UNKNOWN,
    ) -> str:
        ret = super()._map_type(typename, lifetime)
        if lifetime == LifeTime.STATIC and ret and ret[0] == "&":
            return f"&'static {ret[1:]}"
        return ret

    def visit_BinOp(self, node: ast.BinOp) -> str:
        if isinstance(node.op, ast.Pow):
            return f"pow({self.visit(node.left)}, {self.visit(node.right)})"

        op = self.visit(node.op)
        left_type_id, _ = get_type_info(node.left)
        right_type_id, _ = get_type_info(node.right)
        op_type_id, _ = get_type_info(node)

        left = self.visit(node.left)
        right = self.visit(node.right)

        left_rank = WIDTH_RANK.get(resolve_type_str(left_type_id), -1)
        right_rank = WIDTH_RANK.get(resolve_type_str(right_type_id), -1)

        if op_type_id != self._default_type:
            op_rank = WIDTH_RANK.get(resolve_type_str(op_type_id), -1)
            if op_rank > left_rank:
                left = self._cast(left, RANK_TO_TYPE[op_rank])
            if op_rank > right_rank:
                right = self._cast(right, RANK_TO_TYPE[op_rank])

        # Multiplication and division binds tighter
        # (has higher precedence) than addition and subtraction.
        # To visually communicate this we omit spaces
        # when multiplying and dividing.
        if isinstance(node.op, (ast.Mult, ast.Div)):
            if isinstance(node.left, ast.BinOp) and isinstance(
                node.left.op, (ast.Add, ast.Sub)
            ):
                left = f"({left})"
            return f"({left}{op}{right})"
        elif isinstance(node.op, (ast.Add, ast.Sub)):
            return f"{left} {op} {right}"
        else:
            return f"({left} {op} {right})"

    def visit_Compare(self, node: ast.Compare) -> str:
        if isinstance(node.ops[0], ast.In):
            return self.visit_In_comparison(node)

        left_node = node.left
        right_node = node.comparators[0]
        op = self.visit(node.ops[0])

        left = self.visit(left_node)
        right = self.visit(right_node)

        left_type_id, _ = get_type_info(left_node)
        right_type_id, _ = get_type_info(right_node)

        # 1. Handle references
        # (dereference if one side is a reference and other is not)
        if not is_rust_reference(left_node) and is_rust_reference(right_node):
            right = f"*{right}"
        if is_rust_reference(left_node) and not is_rust_reference(right_node):
            left = f"*{left}"

        # 2. Handle boolean comparison simplification
        # (Clippy fix: bool_comparison)
        # e.g., if x == true -> if x
        if isinstance(node.ops[0], ast.Eq):
            if right == "true":
                return left
            if left == "true":
                return right
            if right == "false":
                return f"!{left}"
            if left == "false":
                return f"!{right}"
        if isinstance(node.ops[0], ast.NotEq):
            if right == "true":
                return f"!{left}"
            if left == "true":
                return f"!{right}"
            if right == "false":
                return left
            if left == "false":
                return right

        # 3. Handle type ranking and casting
        left_rank = WIDTH_RANK.get(resolve_type_str(left_type_id), -1)
        right_rank = WIDTH_RANK.get(resolve_type_str(right_type_id), -1)

        if left_rank > right_rank != -1:
            right = self._cast(right, str(left_type_id))
        elif right_rank > left_rank != -1:
            left = self._cast(left, str(right_type_id))

        return f"{left} {op} {right}"

    def visit_In_comparison(self, node) -> str:
        left = self.visit(node.left)
        right = self.visit(node.comparators[0])
        return f"{right}.any({left})"
