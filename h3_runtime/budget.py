"""Token limits for the attention backend selected at ComfyUI startup."""
import ast
from functools import lru_cache
from importlib.metadata import version, PackageNotFoundError
from importlib.util import find_spec
from pathlib import Path

DEFAULT_BUDGET = 85_000


def has_int64_offsets(source):
    """Recognize upstream SageAttention #387 in both per-thread kernels."""
    kernels = {"quant_query_per_thread_int8_kernel", "quant_key_per_thread_int8_kernel"}
    for fn in ast.parse(source).body:
        if not isinstance(fn, ast.FunctionDef) or fn.name not in kernels:
            continue
        assignments = {n.targets[0].id: ast.unparse(n.value)
                       for n in fn.body if isinstance(n, ast.Assign)
                       and isinstance(n.targets[0], ast.Name)}
        if all(assignments.get(var, "").endswith(".to(tl.int64)")
               for var in ("off_blk", "off_b", "off_h")):
            kernels.remove(fn.name)
    return not kernels


@lru_cache(maxsize=1)
def budget_info():
    from comfy import model_management
    if not model_management.sage_attention_enabled():
        return 300_000, "SageAttention не используется"
    try:
        label = "SageAttention " + version("sageattention")
    except PackageNotFoundError:
        label = "SageAttention"
    try:
        spec = find_spec("sageattention")
        path = Path(spec.origin).parent / "triton" / "quant_per_thread.py"
        fixed = has_int64_offsets(path.read_text(encoding="utf-8-sig"))
    except (AttributeError, OSError, ValueError, SyntaxError, TypeError, ImportError):
        fixed = False
    # Fused H3 QKV stride is 21504. Leave margin below the signed 32-bit
    # Triton boundary and the separate unsigned 32-bit CUDA V boundary.
    if fixed:
        return 199_000, label + " · int64 Q/K подтверждено"
    return 99_000, label + " · исправление #387 не подтверждено"
