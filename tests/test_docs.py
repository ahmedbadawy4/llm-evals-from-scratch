"""Every Python block in the chapters must run. The documents cannot drift from the code."""

import contextlib
import io
import re
from pathlib import Path

import pytest

CHAPTERS = sorted((Path(__file__).parents[1] / "chapters").glob("*.md"))
BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def test_chapters_exist() -> None:
    assert len(CHAPTERS) == 10


@pytest.mark.parametrize("chapter", CHAPTERS, ids=lambda p: p.name)
def test_python_blocks_run(chapter: Path) -> None:
    namespace: dict[str, object] = {}
    for block in BLOCK.findall(chapter.read_text(encoding="utf-8")):
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(block, str(chapter), "exec"), namespace)
