"""Run every Python snippet on the site. Usage: uv run --with scikit-learn --with pandas scripts/check_code.py"""
import pathlib, re, sys, types
bad = n = 0
for f in sorted(pathlib.Path(__file__).parent.parent.glob("src/content/**/*.md")):
    for i, code in enumerate(re.findall(r"^```python\n(.*?)^```", f.read_text(), re.S | re.M)):
        n += 1
        m = sys.modules["snippet"] = types.ModuleType("snippet")      # a real module, so that classes can be pickled
        try: exec(compile(code, f"{f.name}#{i+1}", "exec"), m.__dict__)
        except Exception as e: bad += 1; print("FAIL", f.parent.name, f.name, i + 1, type(e).__name__, e)
print(f"{n} snippets, {bad} failed"); sys.exit(bool(bad))
