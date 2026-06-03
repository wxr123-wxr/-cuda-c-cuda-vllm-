from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
README_PATH = REPO_ROOT / "README.md"
DOCS_README_PATH = REPO_ROOT / "docs" / "README.md"


def _extract_markdown_links(markdown: str) -> list[str]:
    pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    return [match.group(1).strip() for match in pattern.finditer(markdown)]


def _iter_local_relative_links(markdown: str) -> list[str]:
    links: list[str] = []
    for link in _extract_markdown_links(markdown):
        if link.startswith(("http://", "https://", "mailto:", "#")):
            continue
        if link.startswith("<") and link.endswith(">"):
            link = link[1:-1]
        links.append(link)
    return links


def test_root_readme_contains_showcase_sections() -> None:
    markdown = README_PATH.read_text(encoding="utf-8")

    required_sections = [
        "# mytrue_vllm",
        "## Why This Project",
        "## Key Features",
        "## Verified Results",
        "## Architecture Overview",
        "## Quick Start",
        "## Repository Guide",
        "## Scope and Non-Goals",
        "## Roadmap",
    ]

    for section in required_sections:
        assert section in markdown


def test_docs_readme_contains_curated_navigation_sections() -> None:
    markdown = DOCS_README_PATH.read_text(encoding="utf-8")

    required_sections = [
        "# mytrue_vllm Docs",
        "## 推荐阅读顺序",
        "## 文档分区",
        "## 1. 框架总览",
        "## 2. 项目包装与面试证据",
        "## 3. 历史阶段实现记录",
    ]

    for section in required_sections:
        assert section in markdown


def test_root_readme_relative_links_exist() -> None:
    markdown = README_PATH.read_text(encoding="utf-8")

    for link in _iter_local_relative_links(markdown):
        resolved = (README_PATH.parent / link).resolve()
        assert resolved.exists(), f"Broken README link: {link}"


def test_docs_readme_relative_links_exist() -> None:
    markdown = DOCS_README_PATH.read_text(encoding="utf-8")

    for link in _iter_local_relative_links(markdown):
        resolved = (DOCS_README_PATH.parent / link).resolve()
        assert resolved.exists(), f"Broken docs README link: {link}"
