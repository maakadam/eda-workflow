"""Check a branch for the OpenAI API key before it is pushed. Prints counts, never values.

Usage:
    poetry run python scripts/check_credentials.py          # compare HEAD with origin/main
    poetry run python scripts/check_credentials.py <base>   # compare HEAD with another base

Exit 0: clean. Exit 1: the key (its exact value from .env, or anything shaped like an
OpenAI key) is in the diff or the commit messages, or .env is tracked. Exit 2: the check
could not run (git failed); that is not a pass.
"""

import re
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
KEY_NAME = "OPENAI_API_KEY"
PLACEHOLDER = "your_openai_api_key_here"
# Any OpenAI-style key, whatever its value: sk-..., sk-proj-..., sk-svcacct-...
KEY_SHAPE = re.compile(r"sk-[A-Za-z0-9_-]{20,}")
NEVER_TRACKED = [".env"]


def git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, check=True, cwd=ROOT)
    return result.stdout.decode("utf-8", errors="replace")


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "origin/main"

    # Read the key without putting it in os.environ or printing it.
    key = (dotenv_values(ROOT / ".env").get(KEY_NAME) or "").strip()
    has_key = bool(key) and key != PLACEHOLDER

    try:
        text = git("diff", f"{base}...HEAD") + git("log", f"{base}..HEAD", "--format=%B")
        tracked = git("ls-files", *NEVER_TRACKED).split()
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        print(f"git failed, so nothing was checked (is '{base}' a branch here? try git fetch): {error}")
        return 2

    hits = []
    if has_key:
        count = text.count(key)
        print(f"{KEY_NAME} value: {count} matches")
        if count:
            hits.append(f"{KEY_NAME} value")
    else:
        print(f"{KEY_NAME} not set in .env; checked the key shape only.")
    shape_count = len(KEY_SHAPE.findall(text))
    print(f"OpenAI key shape: {shape_count} matches")
    if shape_count:
        hits.append("OpenAI key shape")
    print(f"tracked {', '.join(NEVER_TRACKED)}: {len(tracked)}")
    if tracked:
        hits.append("tracked .env")

    if hits:
        print(f"Do not push: {', '.join(hits)}.")
        return 1
    print(f"Clean: no API key in the diff or commit messages since {base}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
