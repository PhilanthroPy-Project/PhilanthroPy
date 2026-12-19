"""MkDocs hooks: fill the build-time placeholders on the in-browser check page.

``{{ philanthropy_version }}`` is the version the docs were built from, and
``{{ gift_source_options }}`` is one ``<option>`` per entry of ``GIFT_SOURCES``,
so the page's source dropdown cannot drift from the CLI's.
"""

from philanthropy import __version__
from philanthropy.ingest import GIFT_SOURCES


def on_page_markdown(markdown, page, config, files):
    if page.file.src_uri != "try/index.md":
        return markdown
    options = "\n".join(
        f'<option value="{s}"{" selected" if s == "civicrm" else ""}>{s}</option>'
        for s in GIFT_SOURCES
    )
    return (markdown
            .replace("{{ philanthropy_version }}", __version__)
            .replace("{{ gift_source_options }}", options))
