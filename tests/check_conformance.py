"""Run the official HTTP suite on dummy Graphiti state, for both wire revisions."""
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

binary = Path(sys.argv[1]).resolve()
fixture = subprocess.Popen([sys.executable, "tests/protocol_fixture.py", "--http"])
failed = False
try:
    deadline = time.monotonic() + 15
    while True:
        try:
            urlopen("http://127.0.0.1:19331/mcp", timeout=0.2).close()
            break
        except HTTPError:
            break
        except URLError:
            if fixture.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("dummy fixture did not start") from None
            time.sleep(0.1)
    for version in ["2025-11-25", "2026-07-28"]:
        output = Path("conformance-results") / version
        output.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            ["node", str(binary), "server", "--url", "http://127.0.0.1:19331/mcp",
             "--spec-version", version, "--timeout", "30000", "--output-dir", str(output)],
            capture_output=True, text=True, timeout=180,
        )
        (output / "run.log").write_text(result.stdout + "\n" + result.stderr)
        print(f"{version}: exit {result.returncode}; {output}/run.log", flush=True)
        failed |= result.returncode != 0
finally:
    fixture.terminate()
    try:
        fixture.wait(timeout=10)
    except subprocess.TimeoutExpired:
        fixture.kill()
        fixture.wait()
sys.exit(1 if failed else 0)
