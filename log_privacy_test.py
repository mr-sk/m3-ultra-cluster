"""Static checks that the server keeps no prompt or reply text by default: no log line
formats generated text or exception messages that quote it, and traces are opt-in.
usage: python3 log_privacy_test.py vlm_cluster_server.py
"""
import ast, re, sys

src = open(sys.argv[1]).read()
tree = ast.parse(src)
TEXT_VARS = {"raw", "text", "body", "answer", "reasoning", "content", "_text"}
bad = []


def names_in(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | \
           {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and n.value in TEXT_VARS}


for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "log"):
    for fv in (n for a in call.args for n in ast.walk(a) if isinstance(n, ast.FormattedValue)):
        if isinstance(fv.value, ast.Call) and getattr(fv.value.func, "id", None) == "len":
            continue  # a length is fine
        used = names_in(fv.value)
        if used & TEXT_VARS:
            bad.append(f"line {call.lineno}: log formats text ({', '.join(sorted(used & TEXT_VARS))})")
        seg = ast.get_source_segment(src, call) or ""
        if "DSML" in seg and isinstance(fv.value, ast.Name) and fv.value.id == "e":
            bad.append(f"line {call.lineno}: DSML parse error message can quote the model's output")

m = re.search(r"^TRACE_DIR = (.+)$", src, re.M)
if not m or "dsv4-traces" in m.group(1).split("#")[0]:
    bad.append("traces are on by default (TRACE_DIR set at import)")

for b in bad:
    print("FAIL", b)
print("ok" if not bad else f"{len(bad)} problem(s)")
sys.exit(1 if bad else 0)
