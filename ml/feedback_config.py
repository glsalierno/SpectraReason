"""Configuration for the optional molecule-feedback button in HTML reports.

The button is opt-in and unobtrusive. When configured, it appears below each
spectrum interpretation and opens a pre-filled Google Form in a new tab:

    Was this right? Tell us what molecule you ran.

Configure the form URL and optional entry field IDs with environment variables
or a JSON config file. When the form URL is missing, the button is omitted.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

ENV_FEEDBACK_FORM_URL = "SPECTRAREASON_FEEDBACK_FORM_URL"
ENV_FEEDBACK_ENTRY_VERSION = "SPECTRAREASON_FEEDBACK_ENTRY_VERSION"
ENV_FEEDBACK_ENTRY_GROUPS = "SPECTRAREASON_FEEDBACK_ENTRY_GROUPS"
ENV_FEEDBACK_ENTRY_SPECTRUM_ID = "SPECTRAREASON_FEEDBACK_ENTRY_SPECTRUM_ID"
ENV_FEEDBACK_CONFIG = "SPECTRAREASON_FEEDBACK_CONFIG"

DEFAULT_VERSION = "v1.2.0"
DEFAULT_BUTTON_TEXT = "Was this right? Tell us what molecule you ran."
_PLACEHOLDER_MARKERS = ("PLACEHOLDER", "YOUR_FORM_ID", "example.invalid")


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _is_placeholder_url(url: str) -> bool:
    upper = url.upper()
    return any(marker in upper for marker in _PLACEHOLDER_MARKERS)


class FeedbackConfig:
    """Google Form molecule-feedback configuration.

    When configured, the report button opens a pre-filled form containing:
    - SpectraReason version (``v1.2.0``)
    - Top predicted functional groups
    - Optional spectrum identifier

    The user then enters the molecule (name, CAS, or SMILES) and whether the
    calls were right or missed anything.
    """

    def __init__(
        self,
        form_url: str | None = None,
        entry_version: str | None = None,
        entry_groups: str | None = None,
        entry_spectrum_id: str | None = None,
        version: str = DEFAULT_VERSION,
    ) -> None:
        self.form_url = _clean(form_url if form_url is not None else os.environ.get(ENV_FEEDBACK_FORM_URL))
        self.entry_version = _clean(
            entry_version if entry_version is not None else os.environ.get(ENV_FEEDBACK_ENTRY_VERSION)
        )
        self.entry_groups = _clean(
            entry_groups if entry_groups is not None else os.environ.get(ENV_FEEDBACK_ENTRY_GROUPS)
        )
        self.entry_spectrum_id = _clean(
            entry_spectrum_id if entry_spectrum_id is not None else os.environ.get(ENV_FEEDBACK_ENTRY_SPECTRUM_ID)
        )
        self.version = version or DEFAULT_VERSION

    @property
    def is_configured(self) -> bool:
        """True when a usable Google Form URL is present."""
        if not self.form_url or _is_placeholder_url(self.form_url):
            return False
        parsed = urlparse(self.form_url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    def build_prefilled_url(
        self,
        functional_groups: list[str] | None = None,
        spectrum_id: str | None = None,
    ) -> str | None:
        """Return a pre-filled form URL, or ``None`` when unconfigured."""
        if not self.is_configured or not self.form_url:
            return None

        base_url = self.form_url
        params: dict[str, str] = {}
        if self.entry_version:
            params[self.entry_version] = self.version
        if self.entry_groups and functional_groups:
            params[self.entry_groups] = ", ".join(
                str(g).replace("_", " ") for g in functional_groups[:5] if str(g).strip()
            )
        if self.entry_spectrum_id and spectrum_id:
            params[self.entry_spectrum_id] = str(spectrum_id)

        if not params:
            return base_url
        joiner = "&" if "?" in base_url else "?"
        return base_url.rstrip("&") + joiner + urlencode(params)

    def render_button_html(
        self,
        functional_groups: list[str] | None = None,
        spectrum_id: str | None = None,
        button_text: str = DEFAULT_BUTTON_TEXT,
        css_class: str = "feedback-btn",
    ) -> str:
        """Render the feedback button, or an empty string when unconfigured."""
        url = self.build_prefilled_url(functional_groups, spectrum_id)
        if not url:
            return ""
        escaped_url = html.escape(url, quote=True)
        escaped_text = html.escape(button_text)
        escaped_class = html.escape(css_class, quote=True)
        return (
            '<div class="feedback-container">'
            f'<a href="{escaped_url}" target="_blank" rel="noopener noreferrer" class="{escaped_class}">'
            f"{escaped_text}</a></div>"
        )


FEEDBACK_BUTTON_CSS = """
.feedback-container { margin: 1.25em 0 0.25em; text-align: left; }
.feedback-btn {
  display: inline-block;
  padding: 0.45em 0.9em;
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  color: #334155;
  text-decoration: none;
  font-size: 0.92em;
}
.feedback-btn:hover { background: #fff; border-color: #94a3b8; }
"""


def load_feedback_config(
    *,
    form_url: str | None = None,
    entry_version: str | None = None,
    entry_groups: str | None = None,
    entry_spectrum_id: str | None = None,
    config_path: str | Path | None = None,
    version: str = DEFAULT_VERSION,
) -> FeedbackConfig:
    """Load feedback config from explicit args, a JSON file, then environment variables."""
    data: dict[str, Any] = {}
    path = config_path or os.environ.get(ENV_FEEDBACK_CONFIG)
    if path:
        cfg_path = Path(path)
        if cfg_path.is_file():
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
    return FeedbackConfig(
        form_url=form_url if form_url is not None else data.get("form_url"),
        entry_version=entry_version if entry_version is not None else data.get("entry_version"),
        entry_groups=entry_groups if entry_groups is not None else data.get("entry_groups"),
        entry_spectrum_id=(
            entry_spectrum_id if entry_spectrum_id is not None else data.get("entry_spectrum_id")
        ),
        version=str(data.get("version") or version),
    )


def get_default_feedback_config() -> FeedbackConfig:
    """Return feedback config from environment variables / optional JSON path."""
    return load_feedback_config()


def top_groups_from_pipeline(pipeline: dict[str, Any], *, n: int = 5) -> list[str]:
    """Extract top predicted functional-group labels from a pipeline result."""
    groups: list[str] = []
    ml_ref = pipeline.get("ml_refinement") or {}
    scored: list[tuple[str, float]] = []
    for key in ("subtle", "basic"):
        block = ml_ref.get(key) or {}
        probs = block.get("ml_probabilities") or {}
        for lab, p in probs.items():
            scored.append((str(lab), float(p)))
        if scored:
            break
    if scored:
        scored.sort(key=lambda kv: -kv[1])
        for lab, _p in scored:
            if lab not in groups:
                groups.append(lab)
            if len(groups) >= n:
                return groups
    assigns = (pipeline.get("rule_assignments") or {}).get("assignments") or {}
    ranked = sorted(
        (
            (str(lab), float(ent.get("score", 0) or 0))
            for lab, ent in assigns.items()
            if isinstance(ent, dict)
        ),
        key=lambda kv: -kv[1],
    )
    for lab, _score in ranked:
        if lab not in groups:
            groups.append(lab)
        if len(groups) >= n:
            break
    return groups[:n]


def render_feedback_section(
    pipeline: dict[str, Any],
    config: FeedbackConfig | None = None,
    spectrum_name: str | None = None,
) -> str:
    """Render the feedback button for one spectrum, or ``""`` when unconfigured."""
    if config is None:
        config = get_default_feedback_config()
    if not config.is_configured:
        return ""
    return config.render_button_html(
        functional_groups=top_groups_from_pipeline(pipeline),
        spectrum_id=spectrum_name,
    )
