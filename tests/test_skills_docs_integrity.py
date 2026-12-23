"""Check the deployment entry points and their local documentation references."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[1]
ROOT = SKILLS.parents[1]
CANONICAL = SKILLS / "fpga-nn-deploy/SKILL.md"
ORDER = SKILLS / "ORDER.md"
ENTRY_POINTS = (
    ROOT / ".agents/skills/fpga-nn-deploy/SKILL.md",
    ROOT / ".claude/skills/fpga-nn-deploy/SKILL.md",
    CANONICAL,
)
DOCS = (
    CANONICAL,
    ORDER,
    SKILLS / "board-profiles/DE25Nano/board_profile.md",
    SKILLS / "board-profiles/DE25Nano/known_issues.md",
    *(SKILLS / name / "SKILL.md" for name in (
        "altera-hls-convert", "questa-sim", "quartus-manager", "workflow-manager",
        "board-host-io", "workflow-memory", "tensorflow-to-fpga", "pytorch-to-fpga",
        "zynq-deploy",
    )),
)
MARKDOWN_LINK = re.compile(r"\[[^\]\n]*\]\(\s*(<[^>\n]+>|[^()\s]+)")
COMMAND_PATH = re.compile(r"\bopt4-workflow/skills/(?:[\w.-]+/)+[\w.-]+\.py\b")
STALE_PATH = re.compile(r"c:[\\/]users[\\/]administrator\b", re.IGNORECASE)
OBSOLETE_CAP = re.compile(
    r"(?:default|默认)[^.\n]{0,40}(?:80\s*%|150[\s-]*(?:DSP|个\s*DSP))"
    r"|(?:80\s*%|150[\s-]*DSP)[^.\n]{0,15}(?:by default|默认)"
    r"|resource_fraction_max\s*:\s*0\.8\b",
    re.IGNORECASE,
)


def local_links(doc, body):
    for match in MARKDOWN_LINK.finditer(body):
        link = urlsplit(match[1].strip("<>"))
        if not (link.scheme or link.netloc):
            target = (doc.parent / unquote(link.path)).resolve() if link.path else doc
            yield target, unquote(link.fragment)


def markdown_anchors(doc):
    headings = re.findall(r"^#{1,6}\s+(.+?)\s*$", doc.read_text(encoding="utf-8"), re.MULTILINE)
    return {
        re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")
        for heading in headings
    }


@pytest.mark.parametrize("doc", ENTRY_POINTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_deployment_entry_points(doc):
    assert doc.is_file() and not doc.is_symlink()
    delimiter, frontmatter, body = doc.read_text(encoding="utf-8").split("---", 2)
    assert not delimiter
    metadata = yaml.safe_load(frontmatter)
    assert metadata["name"] == "fpga-nn-deploy"
    assert isinstance(metadata["description"], str) and metadata["description"].strip()
    links = {target for target, _ in local_links(doc, body)}
    expected = {ROOT / "AGENTS.md", ORDER}
    if doc != CANONICAL:
        expected.add(CANONICAL)
        assert not COMMAND_PATH.search(body)
    assert expected <= links
    assert all(target.exists() for target in links)


@pytest.mark.parametrize("doc", DOCS, ids=lambda path: path.relative_to(SKILLS).as_posix())
def test_local_references_and_current_defaults(doc):
    body = doc.read_text(encoding="utf-8")
    for target, anchor in local_links(doc, body):
        assert target.is_relative_to(ROOT) and target.exists(), f"Broken link to {target}"
        if anchor and target.suffix.lower() == ".md":
            assert anchor in markdown_anchors(target), f"Broken anchor {target}#{anchor}"
    for command in COMMAND_PATH.findall(body):
        assert (ROOT / command).is_file(), f"Missing command file {command}"
    assert not STALE_PATH.search(body)
    assert not OBSOLETE_CAP.search(body)
