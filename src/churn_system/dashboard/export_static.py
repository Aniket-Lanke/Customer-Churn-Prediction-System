"""Export a standalone static HTML version of the Churn Retention Dashboard."""

from pathlib import Path
from typing import Any, Dict
from jinja2 import Environment, FileSystemLoader, select_autoescape

from churn_system.logging_utils import get_logger

logger = get_logger(__name__)


def export_static_dashboard(analytics_data: Dict[str, Any], output_path: Path) -> Path:
    """Render the dashboard template with embedded JSON into a standalone HTML file."""
    template_dir = Path(__file__).resolve().parent / "templates"
    env = Environment(
        loader=FileSystemLoader(str(template_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("index.html")
    rendered = template.render(analytics_data=analytics_data, static_mode=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    logger.info("Exported standalone HTML dashboard to %s", output_path)
    return output_path
