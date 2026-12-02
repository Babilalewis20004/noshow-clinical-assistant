"""The list of NICE pages to index, and NICE's reuse terms.

Only URLs and titles are committed. The page text is fetched at ingest time and kept in the
local, gitignored index.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    """One indexed page.

    Attributes:
        id: Short stable identifier, also the file stem for manually supplied HTML.
        title: Display title used in citations.
        url: Public page URL used in citations and for fetching.
    """

    id: str
    title: str
    url: str


SOURCES: tuple[Source, ...] = (
    Source(
        "ng197",
        "NICE NG197 Shared decision making: Recommendations",
        "https://www.nice.org.uk/guidance/ng197/chapter/Recommendations",
    ),
    Source(
        "cg76",
        "NICE CG76 Medicines adherence: involving patients in decisions about prescribed "
        "medicines and supporting adherence: Recommendations",
        "https://www.nice.org.uk/guidance/cg76/chapter/Recommendations",
    ),
    Source(
        "cg138",
        "NICE CG138 Patient experience in adult NHS services: Recommendations",
        "https://www.nice.org.uk/guidance/cg138/chapter/Recommendations",
    ),
    Source(
        "ng44",
        "NICE NG44 Community engagement: improving health and wellbeing and reducing health "
        "inequalities: Recommendations",
        "https://www.nice.org.uk/guidance/ng44/chapter/Recommendations",
    ),
    Source(
        "ng5",
        "NICE NG5 Medicines optimisation: the safe and effective use of medicines to enable "
        "the best possible outcomes: Recommendations",
        "https://www.nice.org.uk/guidance/ng5/chapter/Recommendations",
    ),
)

TERMS_URL = "https://www.nice.org.uk/terms-and-conditions"
LICENCE_URL = "https://www.nice.org.uk/reusing-our-content/nice-uk-open-content-licence"
REUSE_URL = "https://www.nice.org.uk/reusing-our-content"

CORPUS_NOTE = (
    "Illustrative corpus: five NICE pages on shared decision making, medicines adherence and "
    "patient engagement. It is not a complete or current view of NICE guidance. Check the "
    "source page before relying on anything."
)

TERMS_NOTICE = (
    "NICE content is subject to NICE's terms and conditions (section 18, 'Notice of Rights'), "
    f"{TERMS_URL}. Those terms say reuse is under the NICE UK Open Content Licence in the "
    "United Kingdom only, and that use for artificial intelligence (AI) purposes is subject to "
    "an approval process and licensing arrangement. Read them and the pages "
    f"{REUSE_URL} and {LICENCE_URL}, and make sure your use is permitted, before building an "
    "index. Do not commit or redistribute the fetched text."
)
