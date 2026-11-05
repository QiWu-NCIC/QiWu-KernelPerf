from __future__ import annotations


def csr_index_limit_error(rows: int, cols: int, nnz: int) -> str | None:
    maximum = 2**31 - 1
    exceeded = [
        f"{name}={value}"
        for name, value in (("rows", rows), ("cols", cols), ("nnz", nnz))
        if value > maximum
    ]
    if exceeded:
        return "unsupported signed int32 CSR index range: " + ", ".join(exceeded) + f"; maximum={maximum}"
    return None
