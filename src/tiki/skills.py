"""Modular scientific microscopy agent skills and default scientific protocol.

Skills are stored as concise, version-controlled Markdown files under
``src/tiki/skills_data/`` and exposed on demand via MCP resources
(``tiki://protocol``, ``tiki://skills``, ``tiki://skills/<slug>``) and prompts
so agents load only the domain guidance relevant to the current analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SKILLS_DIR = Path(__file__).resolve().parent / 'skills_data'

DEFAULT_SCIENTIFIC_PROTOCOL = """# TIKI Scientific Agent Protocol

Follow this concise protocol for scientific bioimage analysis in TIKI.
Skip unnecessary questioning for routine, unambiguous requests (such as
adjusting display contrast, taking a snapshot, or running a single explicitly
specified filter).

1. **Establish the biological objective:** Confirm what biological entity or
   quantity is being measured (e.g. nuclear count, soma fluorescence, puncta
   density, colocalization, ΔF/F activity) before designing a pipeline.
2. **Inspect dimensionality, metadata, and calibration:** Call `tiki_state()`
   first. Verify axis roles (`T`, `Z`, `C`, `Y`, `X`, `?`), physical voxel
   spacing and units, channel identities, data type, saturation, and whether
   the dataset is lazy/out-of-core.
3. **Identify missing experimental context:** Flag unknown axes (`?`), missing
   physical calibration, ambiguous channel assignments, or missing imaging
   modality details rather than silently guessing.
4. **Clarify consequential biological assumptions with the user:** When a
   choice changes scientific interpretation (e.g. 2D slice vs. 3D volume,
   splitting touching nuclei, excluding border objects, background definition,
   or batch execution parameters), ask concisely via `tiki_request_annotation`
   or `tiki_ask_user`.
5. **Preserve original observations:** Never overwrite raw image layers in
   place. Save a baseline checkpoint (`tiki_checkpoint`) before branching.
6. **Consider alternative approaches when appropriate:** For non-trivial
   segmentation or quantification, compare 2–3 biologically plausible methods
   (`tiki_explore_parameters` / `tiki_review_candidates`) rather than committing
   blindly to one heuristic.
7. **Test representative and difficult image regions:** Use
   `tiki_snapshot(mode="sample", ...)` to inspect both unbiased random regions
   and targeted challenging regions (dense clusters, dim signal, edges, Z/T
   extrema) without materializing lazy arrays.
8. **Visually inspect results against raw data:** Always inspect overlays
   (`contours`, `side_by_side`, zoomed crops via `bbox` or `tile_id`) against
   raw intensity data before reporting quantitative conclusions.
9. **Record parameters, failures, and manual interventions:** Log objectives,
   assumptions, rejected approaches, and accepted parameters in working memory
   (`tiki_memory`). Keep manual image-specific edits separate from reusable
   batch rules.
10. **Report uncertainties and limitations:** Never equate algorithm agreement,
    stability, or visual plausibility with ground-truth biological accuracy.
    Explicitly state assumptions, proxy metrics, and unresolved caveats.
11. **Verify the accepted workflow through replay:** Validate scientific
    contracts (`tiki_validate_contract`), clean up the macro, and verify fresh
    replay (`tiki_macro(action="replay")` or `tiki_macro(action="verify", run=True)`).
"""


@dataclass(frozen=True)
class SkillInfo:
    slug: str
    title: str
    summary: str
    tags: tuple[str, ...]
    path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            'slug': self.slug,
            'uri': f'tiki://skills/{self.slug}',
            'title': self.title,
            'summary': self.summary,
            'tags': list(self.tags),
        }


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse minimal YAML-like frontmatter without requiring external dependencies."""
    if not text.startswith('---'):
        return {}, text
    m = re.match(r'^---\s*\n(.*?)\n---\s*\n?(.*)$', text, flags=re.DOTALL)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ':' not in line:
            continue
        k, v = line.split(':', 1)
        meta[k.strip().lower()] = v.strip().strip('"\'')
    return meta, m.group(2)


def list_skills(skills_dir: Path | None = None) -> list[SkillInfo]:
    """Return metadata for all installed scientific skills, sorted by slug."""
    root = skills_dir or SKILLS_DIR
    if not root.is_dir():
        return []
    out: list[SkillInfo] = []
    for p in sorted(root.glob('*.md')):
        slug = p.stem
        text = p.read_text(encoding='utf-8')
        meta, body = _parse_frontmatter(text)
        title = meta.get('title') or ''
        if not title:
            for line in body.splitlines():
                if line.startswith('# '):
                    title = line[2:].strip()
                    break
        title = title or slug.replace('-', ' ').title()
        summary = meta.get('summary') or meta.get('description') or ''
        raw_tags = meta.get('tags') or ''
        tags = tuple(t.strip() for t in re.split(r'[,;]', raw_tags) if t.strip())
        out.append(SkillInfo(slug=slug, title=title, summary=summary, tags=tags, path=p))
    return out


def get_skill(slug: str, skills_dir: Path | None = None) -> tuple[SkillInfo, str]:
    """Load a skill's metadata and full Markdown content by slug."""
    norm = re.sub(r'[^a-z0-9_-]+', '-', str(slug).strip().lower()).strip('-')
    for info in list_skills(skills_dir):
        if info.slug == norm or info.slug.replace('-', '_') == norm.replace('-', '_'):
            return info, info.path.read_text(encoding='utf-8')
    available = [s.slug for s in list_skills(skills_dir)]
    raise KeyError(f'Unknown skill {slug!r}; available skills: {available}')


def search_skills(query: str, skills_dir: Path | None = None) -> list[SkillInfo]:
    """Simple keyword match across skill slugs, titles, summaries, and tags."""
    tokens = [t for t in re.split(r'\s+', str(query).strip().lower()) if t]
    if not tokens:
        return list_skills(skills_dir)
    matches: list[SkillInfo] = []
    for info in list_skills(skills_dir):
        haystack = ' '.join([info.slug, info.title, info.summary, *info.tags]).lower()
        if any(tok in haystack for tok in tokens):
            matches.append(info)
    return matches
