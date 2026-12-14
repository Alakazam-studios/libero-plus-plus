# ABOUTME: Where the generator reads its inputs and keeps its work, set once by environment variables.
# ABOUTME: Every module imports its folders from here; README.md lists each variable and what must be in it.
import os
from pathlib import Path


def _dir(var, default):
    return Path(os.environ.get(var) or default).expanduser()


# A checkout of https://github.com/sylvestf/LIBERO-plus at 4976dc30028e805ff8094b55501d532c48fec182, with its assets
# (Hugging Face Sylvest/LIBERO-plus at dd2bd61b7d9a6fef1abc52d606e983b41886a149) unpacked under libero/libero/assets.
LIBERO_PLUS_REPO = _dir("LIBERO_PLUS_REPO", "LIBERO-plus")
WORK_DIR = _dir("LPP_WORK_DIR", "lpp-work")  # draws, the writer's request cache, fetched scene XMLs
POOL_DIR = _dir("LPP_POOL_DIR", WORK_DIR / "pool")  # unused_pool.py --out
WRITER_DIR = WORK_DIR / "writer"
XML_CACHE = WORK_DIR / "xml-cache"
# One JSON row per LIBERO-Plus test case (key, case_name, suite, axis, difficulty, bddl, initial_state, instruction,
# classification). Only the reference and pool-audit commands read it; a draw never does.
TEST_CATALOG = _dir("LPP_TEST_CATALOG", WORK_DIR / "test-catalog.jsonl")
