"""Execute the identical README and docs quick-start and check the constrained optimum."""

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    code = []
    for path in (ROOT / "README.md", ROOT / "docs/quickstart.md"):
        code.append(re.search(r"```python\n(.*?)\n```", path.read_text(), re.S).group(1))
    assert code[0] == code[1], "The README and documentation quick-start differ."
    namespace = {}
    exec(compile(code[0], "quickstart", "exec"), namespace)
    np.testing.assert_allclose(np.asarray(namespace["params"]), [-2/3, 1/3, 4/3], atol=1e-5)
    assert float(np.linalg.norm(namespace["constraint_fn"](namespace["params"]))) < 1e-5
    print("Quick-start solution and constraint checks passed.")


if __name__ == "__main__":
    main()
