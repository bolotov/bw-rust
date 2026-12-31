from ..src.transpiler import RustTranspiler


def test_rust_type_map():
    rust = RustTranspiler()
    assert int in rust._type_map
    assert rust._type_map[int] == "i32"
