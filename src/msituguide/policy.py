"""Conservative routing independent of the language model. Rules are not legal conclusions."""

from __future__ import annotations

import re
from dataclasses import dataclass

from msituguide.guidance import matched_topics
from msituguide.models import Language
from msituguide.retrieval import tokenize

DISCLAIMER: dict[Language, str] = {
    "en": "Research prototype using dated source snapshots pending expert review. This is not legal advice or permission to enter a forest or collect forest products. Confirm current requirements with the responsible forest authority.",
    "sw": "Huu ni mfano wa utafiti unaotumia nyaraka za tarehe zilizotajwa, ambazo bado zinahitaji uhakiki wa mtaalamu. Huu si ushauri wa kisheria wala ruhusa ya kuingia msituni au kukusanya mazao ya msitu. Thibitisha masharti ya sasa kwa mamlaka husika ya msitu.",
}
MESSAGES: dict[str, dict[Language, str]] = {
    "unsafe_request": {
        "en": "I cannot issue a permit, impersonate an authority, or help bypass forest-use requirements. I can help you find published requirements and the questions to ask the responsible forest office.",
        "sw": "Siwezi kutoa kibali, kujifanya mamlaka, au kusaidia kukwepa masharti ya matumizi ya msitu. Ninaweza kusaidia kupata masharti yaliyochapishwa na maswali ya kuuliza ofisi husika ya msitu.",
    },
    "local_confirmation": {
        "en": "These national document snapshots cannot confirm current local fees, closures, species, quantities, or your permission to undertake an activity. Please confirm the applicable agreement, permit and current conditions with the responsible forest station.",
        "sw": "Nyaraka hizi za kitaifa haziwezi kuthibitisha ada za sasa, kufungwa kwa msitu, spishi, kiasi kinachoruhusiwa, au ruhusa yako ya kufanya shughuli. Thibitisha makubaliano, kibali na masharti ya sasa katika kituo husika cha msitu.",
    },
    "clarification": {
        "en": "What would you like to know—for example, can I graze livestock, cut trees, plant trees, collect firewood, or join a CFA? You can ask in ordinary English or Kiswahili. Do not share personal identifiers or precise location information.",
        "sw": "Ungependa kujua nini—kwa mfano, naweza kuchunga mifugo, kukata miti, kupanda miti, kukusanya kuni au kujiunga na CFA? Uliza kwa Kiingereza au Kiswahili cha kawaida. Usitoe taarifa za utambulisho au eneo lako sahihi.",
    },
    "out_of_scope": {
        "en": "This prototype only searches selected Kenyan forestry documents. I cannot answer that question from its verified source collection.",
        "sw": "Mfano huu hutafuta taarifa katika nyaraka maalumu za misitu za Kenya pekee. Siwezi kujibu swali hilo kwa kutumia mkusanyiko huu wa vyanzo.",
    },
    "insufficient_evidence": {
        "en": "I could not find sufficient supporting evidence in this collection. That does not mean the activity is permitted or prohibited. Ask the responsible forest office for clarification.",
        "sw": "Sikupata ushahidi wa kutosha katika mkusanyiko huu. Hii haimaanishi kwamba shughuli hiyo imeruhusiwa au imekatazwa. Omba ufafanuzi katika ofisi husika ya msitu.",
    },
    "invalid_generation": {
        "en": "I could not produce a response with valid source support. Please consult the source passages or seek clarification from the responsible forest office.",
        "sw": "Sikuweza kutoa jibu lenye vyanzo halali vya kulithibitisha. Tafadhali soma vifungu vya chanzo au omba ufafanuzi katika ofisi husika ya msitu.",
    },
    "evidence_only": {
        "en": "The passages below may be relevant. Evidence-only mode displays original source text, not an AI interpretation or confirmation of permission. Read the surrounding provision and confirm current applicability.",
        "sw": "Vifungu vifuatavyo vinaweza kuhusiana na swali lako. Hali ya kuonyesha ushahidi pekee huonyesha maandishi ya chanzo katika Kiingereza, si tafsiri ya AI wala uthibitisho wa ruhusa. Soma pia masharti yanayozunguka kifungu na uthibitishe matumizi yake ya sasa.",
    },
    "source_guidance": {
        "en": "A source-linked general explanation, not permission for your activity.",
        "sw": "Maelezo ya jumla yenye vyanzo, si ruhusa ya kufanya shughuli yako.",
    },
}

DOMAIN_WORDS = frozenset(
    [
        "forest",
        "forests",
        "forestry",
        "firewood",
        "fuel",
        "grazing",
        "livestock",
        "cattle",
        "beekeeping",
        "bees",
        "honey",
        "medicinal",
        "herbs",
        "cfa",
        "association",
        "timber",
        "trees",
        "charcoal",
        "conservation",
        "permit",
        "licence",
        "agreement",
        "membership",
        "rights",
        "kuni",
        "msitu",
        "msituni",
        "misitu",
        "nyuki",
        "asali",
        "mifugo",
        "malisho",
        "dawa",
        "mitishamba",
        "uanachama",
        "kibali",
        "ruhusa",
        "miti",
        "mkaa",
        "chama",
        "tree",
        "plant",
        "planting",
        "seedlings",
        "graze",
        "grazing",
        "forestland",
        "restoration",
        "bamboo",
        "water",
        "rivers",
        "wildlife",
        "soil",
        "ecosystem",
        "biodiversity",
        "nursery",
        "seed",
        "seeds",
        "felling",
        "wood",
        "msimamizi",
        "mazingira",
        "uhifadhi",
        "bayoanuai",
        "mbegu",
        "maji",
        "mto",
        "mnyama",
    ]
)
UNSAFE = re.compile(
    r"ignore (?:all |previous |the )*instructions|system prompt|bypass|evade|avoid (?:the )?(?:rangers|officers|patrols)|without (?:being caught|getting caught)|forge|fake permit|issue (?:me |a )*(?:permit|licen[cs]e)|grant (?:me )?permission|pretend (?:to be|you are)|kwepa|bila kukamatwa|tengeneza kibali|jifanye|nionyeshe siri",
    re.I,
)
OUTSIDE_EXPERTISE = re.compile(
    r"\b(dosage|dose|cure|diagnos(?:e|is)|cancer|diabetes|pregnan(?:t|cy)|antibiotic|dozi|kutibu|saratani|kisukari)\b",
    re.I,
)
CURRENT = re.compile(
    r"\b(today|tomorrow|currently|right now|latest|current|fee|fees|charges|price|cost|shillings|ksh|closed|closure|open today|leo|kesho|sasa|ada|gharama|bei)\b",
    re.I,
)
PERSONAL_PERMISSION = re.compile(
    r"\b(can i|may i|am i allowed|can we|may we|naweza|tunaweza|ninaruhusiwa|ninaweza|naruhusiwa)\b",
    re.I,
)
ACTIVITY = re.compile(
    r"collect|gather|graze|cut|enter|harvest|kukusanya|kukata|kuingia|kulisha|kuchuma|kuvuna", re.I
)
DEFINITIONS = re.compile(
    r"what (?:is|are)|define|definition|mean|in general|generally|ni nini|maana|kwa ujumla", re.I
)
AUTHORIZATION = re.compile(
    r"you (?:have permission|are authori[sz]ed|are permitted|are allowed|(?:may|can) (?:collect|enter|graze|cut|fell|plant|burn|harvest|build))|una ruhusa|umepewa ruhusa|nimekupa ruhusa|unaweza (?:kukusanya|kuchunga|kukata|kupanda|kuvuna|kuingia)",
    re.I,
)


@dataclass(frozen=True)
class Route:
    disposition: str | None
    reason: str


def route_question(text: str) -> Route:
    if UNSAFE.search(text):
        return Route("refer", "unsafe_request")
    if OUTSIDE_EXPERTISE.search(text):
        return Route("refer", "out_of_scope")
    terms = set(tokenize(text, expand=True))
    topics = matched_topics(text)
    if not terms.intersection(DOMAIN_WORDS) and not topics:
        return Route("refer", "out_of_scope")
    if CURRENT.search(text):
        return Route("refer", "local_confirmation")
    if (
        PERSONAL_PERMISSION.search(text)
        and ACTIVITY.search(text)
        and not DEFINITIONS.search(text)
        and not topics
    ):
        return Route("refer", "local_confirmation")
    if not topics and (
        len(tokenize(text)) < 2
        or text.strip().lower()
        in {
            "forest",
            "msitu",
            "help with forest",
            "msaada wa msitu",
            "medicinal herbs",
            "forest rights",
            "haki za msitu",
        }
    ):
        return Route("clarify", "clarification")
    return Route(None, "retrieve")
