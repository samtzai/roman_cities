#!/usr/bin/env python3
"""
Build ``data/roman_places_hispania_expanded.{xlsx,csv}``.

The original 98 curated cities (Müller coordinates from ``roman_cities_98_curated_muller.xlsx``)
are kept unchanged and flagged ``is_original98``. New rows are the other places of Ptolemy's
Geography 2.4-2.6 (Baetica, Lusitania, Tarraconensis) whose modern location has been
identified, taken from:

* Ptolemaic coordinates: Graßhoff & Defaux (2019), *Catalog of Ptolemy's Geography, main
  books*, Zenodo, doi:10.5281/zenodo.3585758 (CC BY 4.0), based on Stückelberger & Graßhoff
  (2006). Both recensions are kept; the dataset columns use Xi (Vaticanus gr. 191, the closest
  to the existing Müller values) and fall back to Omega when Xi has no coordinates.
* Identifications / modern coordinates: T. Hotham (2026), *Ptolemy's world, measured*,
  github.com/Tristan-Hotham/ptolemy ``data/matches.csv`` (CC BY 4.0), which matches the
  editors' identifications to Pleiades (re-read here from the Pleiades dump, CC BY 3.0) or
  DARE (CC BY-SA), or gives hand coordinates (~5 km) for capes and river mouths.

Usage::

    python scripts/build_expanded_hispania.py          # downloads sources to data/external/
"""

import os
import re
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "external", "sources")
HOTHAM_COMMIT = "03f01b6c8e37dafa89f00d5ab6317f6d1a0a1c84"
SOURCES = {
    "PtolemyCatalogue.xlsx": "https://zenodo.org/api/records/3585758/files/PtolemyCatalogue.xlsx/content",
    "hotham_matches.csv": f"https://raw.githubusercontent.com/Tristan-Hotham/ptolemy/{HOTHAM_COMMIT}/data/matches.csv",
    "pleiades-places-latest.csv.gz": "https://atlantides.org/downloads/pleiades/dumps/pleiades-places-latest.csv.gz",
}
PROVINCES = {"2.04": "Baetica", "2.05": "Lusitania", "2.06": "Tarraconensis"}
PLACE_TYPES = {"settlement": "city", "mouth": "river_mouth", "cape": "cape", "harbour": "port"}
ISLAND_SECTIONS = ("2.06.77", "2.06.78")  # Pityusae and Baliares
OUT = os.path.join(ROOT, "data", "roman_places_hispania_expanded")


def fetch() -> None:
    os.makedirs(SRC, exist_ok=True)
    for name, url in SOURCES.items():
        path = os.path.join(SRC, name)
        if not os.path.exists(path):
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


# Standard spelling of the 98 curated cities: the ALL-CAPS labels of the curated file (keys, after
# ``strip`` and ``ACCINIPO -> ACINIPPO``) -> the label used everywhere else. It follows the
# catalogue (Graßhoff & Defaux 2019) spelling where this differs from the old label by a typo or a
# wrong word form (Lucus Augusta -> Lucus Augusti, Cartago Nova -> Carthago Nova ...); the other
# labels are only Title-Cased. Labels that coincide with a new place keep a catalogue number
# (``Ebora [2.05.08.08]``), added in ``src/prepare_data.py``.
ORIGINAL_NAMES = {
    "ONUBA LISTURIA": "Onoba Aestuaria",
    "CARTAIA": "Carteia",
    "SEX": "Sexi",
    "OBULCUM": "Obulco",
    "URSONE": "Urso",
    "ASTIGIS": "Astigi",
    "CARMONIA": "Carmo",
    "GADIRA": "Gades",
    "OLIOSIPUM": "Olisipo",
    "PAX JULIA": "Pax Iulia",
    "MYRTILIS IULIA": "Iulia Myrtilis",
    "EBURA": "Ebora",
    "METELLINUM gemellina": "Metellinum",
    "EMERITA": "Augusta Emerita",
    "CARTAGO NOVA": "Carthago Nova",
    "LUCUS AUGUSTA": "Lucus Augusti",
    "LANCIATI": "Lancia",
    "INTERAMNIO FLAVIO": "Interamnium Flavium",
    "LEGIO": "Legio VII Gemina",
    "BEDUNIA": "Baedunia",
    "AQUA FLAVIAE": "Aquae Flaviae",
    "TUDAE": "Tude",
    "JULIOBRIGA": "Iuliobriga",
    "SEGISAMON": "Segisamo",
    "BIROVESCA": "Virovesca",
    "UXAMA ARGAILA": "Uxama Argaela",
    "SISAPONE": "Sisapo",
    "SALTIGA": "Saltigi",
    "SAITABIS": "Saetabis",
    "ILLICIS": "Ilici",
    "ILIBERRIS": "Iliberri",
    "CALAGORINA": "Calagurris",
}


def original_name(label: str) -> str:
    """Standard label of an original city (see ``ORIGINAL_NAMES``; otherwise Title Case)."""
    return ORIGINAL_NAMES.get(label, label.title())


# Catalogue entries that need a hand-written label (by locality, or by catalogue id).
NAME_BY_LOCALITY = {
    "Heiliges Kap": "Sacrum Promontorium (cape)",
    "Heiligtum der Venus": "Templum Veneris",
    "Calpe,Säule des Inneren Meeres": "Calpe (Pillar of the Inner Sea)",
}
NAME_BY_ID = {
    "2.06.20.06": "Templum Veneris (Aphrodisium)",
    "2.03.06.04": "Gulf of the Gabrantovices, rich in harbours",
    "7.03.02.12": "Angle of the Gulf rich in animals",
}

# German phrases of the catalogue (applied in this order, case-insensitive, on whole words)
_PHRASES = (
    ("in den", "into the"),
    ("in die", "into the"),
    ("in dem", "in the"),
    ("auf dem", "on the"),
    ("an der", "at the"),
    ("bei der", "near the"),
    ("zu den", "to the"),
    ("nach der", "to the"),
    ("von den", "from the"),
    ("von der", "of the"),
    ("von dem", "of the"),
    ("aus dem", "from the"),
    ("aus der", "from the"),
    ("aus den", "from the"),
    ("mit dem", "with the"),
    ("mit der", "with the"),
    ("nach dem", "after the"),
    ("gegen Osten", "towards the east"),
    ("nach Süden", "towards the south"),
    ("nach Westen", "towards the west"),
    ("nach Norden", "towards the north"),
    ("nach Osten", "towards the east"),
)

# German words (lower case) -> English; proper names keep their capital
_WORDS = {
    # function words
    "des": "of the",
    "der": "of the",
    "von": "of",
    "vom": "from the",
    "am": "on the",
    "im": "in the",
    "in": "in",
    "bei": "near",
    "beim": "near the",
    "zum": "to the",
    "zur": "to the",
    "zu": "to",
    "den": "the",
    "dem": "the",
    "die": "the",
    "und": "and",
    "aus": "from",
    "mit": "with",
    "nach": "to",
    "gegen": "towards",
    "jenseits": "beyond",
    "diesseits": "this side of",
    "auf": "on",
    "an": "at",
    "durch": "through",
    "ein": "a",
    "eines": "of a",
    "für": "for",
    "davon": "of it",
    "denen": "which",
    "dieser": "this",
    "her": "",
    "hin": "",
    "gleich": "equally",
    "neuer": "new",
    "lemannonischer": "Lemannonian",
    "daneben": "next to it",
    "kommenden": "coming",
    "fliessen": "flow",
    "entspringenden": "rising",
    "beiden": "both",
    "oder": "or",
    "ersten": "first",
    "zweiten": "second",
    "dritten": "third",
    # nouns
    "abzweigung": "branch",
    "aufteilung": "division",
    "teilung": "division",
    "spaltung": "split",
    "vereinigung": "junction",
    "zusammenfluss": "confluence",
    "einmündung": "confluence",
    "ausfluss": "outflow",
    "zufluss": "inflow",
    "quelle": "source",
    "quellen": "sources",
    "quellfluss": "headstream",
    "quellflüsse": "headstreams",
    "quellgebiet": "source area",
    "biegung": "bend",
    "krümmung": "bend",
    "gebirge": "mountains",
    "berg": "mountain",
    "berge": "mountains",
    "bergland": "highland",
    "berglandes": "highland",
    "hügel": "hill",
    "fluss": "river",
    "flusses": "river",
    "flüsse": "rivers",
    "flussarme": "river arms",
    "arm": "arm",
    "armes": "arm",
    "mündungsarm": "mouth arm",
    "mündung": "mouth",
    "mündug": "mouth",
    "ästuar": "estuary",
    "ästuaria": "Aestuaria",
    "golf": "gulf",
    "golfes": "gulf",
    "bucht": "bay",
    "hafen": "port",
    "hain": "grove",
    "heiligtum": "sanctuary",
    "tempel": "temple",
    "altar": "altar",
    "altäre": "altars",
    "kap": "cape",
    "spitze": "tip",
    "landspitze": "headland",
    "südspitze": "southern tip",
    "nordspitze": "northern tip",
    "landenge": "isthmus",
    "halbinsel": "peninsula",
    "insel": "island",
    "inseln": "islands",
    "see": "lake",
    "seen": "lakes",
    "sümpfe": "marshes",
    "küste": "coast",
    "küstenpunkt": "coastal point",
    "strand": "shore",
    "dünen": "dunes",
    "wüste": "desert",
    "meer": "sea",
    "meeres": "sea",
    "meerenge": "strait",
    "wasser": "water",
    "dorf": "village",
    "lager": "camp",
    "kastell": "fort",
    "turm": "tower",
    "türme": "towers",
    "säule": "pillar",
    "säulen": "pillars",
    "pforte": "gate",
    "schlucht": "gorge",
    "schatzkammer": "treasury",
    "orakel": "oracle",
    "warte": "watchtower",
    "ablegeplatz": "landing place",
    "ort": "place",
    "land": "land",
    "gau": "district",
    "ende": "end",
    "ostende": "eastern end",
    "endpunkt": "end point",
    "grenze": "border",
    "grenzpunkt": "boundary point",
    "grenzzeichen": "boundary mark",
    "punkt": "point",
    "schnittpunkt": "intersection",
    "übergang": "crossing",
    "aufstieg": "ascent",
    "anfang": "beginning",
    "beginn": "beginning",
    "mitte": "middle",
    "mittelpunkt": "centre",
    "winkel": "angle",
    "zipfel": "tip",
    "horn": "horn",
    "teil": "part",
    "parallel": "parallel",
    "ausgangsbasis": "starting point",
    "fernhandel": "long-distance trade",
    "norden": "north",
    "süden": "south",
    "südens": "south",
    "osten": "east",
    "westen": "west",
    "götter": "gods",
    "dämonen": "demons",
    "frauen": "women",
    "löwen": "lions",
    "bären": "bears",
    "adler": "eagles",
    "vögel": "birds",
    "dioskuren": "Dioscuri",
    "hesperiden": "Hesperides",
    "satyrn": "satyrs",
    "stadt": "city",
    # adjectives (lower case, any ending)
    "heilig": "sacred",
    "heilige": "sacred",
    "heiliger": "sacred",
    "heiliges": "sacred",
    "namenlose": "unnamed",
    "namenloser": "unnamed",
    "namenloses": "unnamed",
    "namenlosen": "unnamed",
    "unbekanntes": "unknown",
    "große": "great",
    "grosse": "great",
    "grossen": "great",
    "grosser": "great",
    "grosses": "great",
    "gross": "great",
    "grösserer": "larger",
    "kleine": "small",
    "kleiner": "small",
    "kleines": "small",
    "nächste": "next",
    "nächstes": "next",
    "erste": "first",
    "zweite": "second",
    "dritte": "third",
    "drittes": "third",
    "eigentliches": "proper",
    "innerster": "innermost",
    "inneren": "Inner",
    "inneres": "inner",
    "weisse": "white",
    "schwarze": "black",
    "schwarzen": "black",
    "schöne": "beautiful",
    "schöner": "beautiful",
    "hafenreicher": "rich in harbours",
    "tierreichen": "rich in animals",
    "goldenen": "golden",
    "rettenden": "saving",
    "sumpfige": "marshy",
    "verbranntes": "burnt",
    "mager": "lean",
    "nördliche": "northern",
    "nördlicher": "northern",
    "nördliches": "northern",
    "nördlichere": "more northern",
    "nördlicheren": "more northern",
    "nördlichste": "northernmost",
    "nördlichsten": "northernmost",
    "nördlichstes": "northernmost",
    "nördlich": "north of",
    "nördl": "northern",
    "südliche": "southern",
    "südlicher": "southern",
    "südliches": "southern",
    "südlicheren": "more southern",
    "südlich": "south of",
    "südl": "southern",
    "östliche": "eastern",
    "östlicher": "eastern",
    "östliches": "eastern",
    "östlichste": "easternmost",
    "östl": "eastern",
    "westliche": "western",
    "westlicher": "western",
    "westliches": "western",
    "westlich": "west of",
    "westl": "western",
    "phönizischer": "Phoenician",
    "phönizischen": "Phoenician",
    "asiatisches": "Asian",
    "europäisches": "European",
    "baliarischen": "Balearic",
    "lemannischen": "Lemannian",
    "hyperboreischen": "Hyperborean",
    "hyperboreisches": "Hyperborean",
    "arabischen": "Arabian",
    "thrakischen": "Thracian",
    "ambrakischen": "Ambracian",
    "numidischen": "Numidian",
    "rhipäisches": "Rhipaean",
    "böotisches": "Boeotian",
    "oitäischer": "Oetaean",
    "erythräisches": "Erythraean",
    "serisches": "Serican",
    "bolbitinische": "Bolbitine",
    "mendesische": "Mendesian",
    "pelusische": "Pelusiac",
    "sebennytische": "Sebennytic",
    "tanitische": "Tanitic",
    "pathmetische": "Phatmetic",
    "herakleotische": "Heracleotic",
    "gabäische": "Gabaean",
    "sabäische": "Sabaean",
    "akrokeraunische": "Acroceraunian",
    "bubastikos": "Bubastic",
    # exonyms / names
    "ägypten": "Egypt",
    "äthiopien": "Ethiopia",
    "indien": "India",
    "libyen": "Libya",
    "arachosien": "Arachosia",
    "armenien": "Armenia",
    "asien": "Asia",
    "baktrien": "Bactria",
    "bithynien": "Bithynia",
    "bithyniens": "Bithynia",
    "galatien": "Galatia",
    "gedrosien": "Gedrosia",
    "germanien": "Germania",
    "judäa": "Judaea",
    "kappadokien": "Cappadocia",
    "karmanien": "Carmania",
    "lykien": "Lycia",
    "medien": "Media",
    "pamphylien": "Pamphylia",
    "parthien": "Parthia",
    "phrygien": "Phrygia",
    "pierien": "Pieria",
    "pisidien": "Pisidia",
    "sarmatien": "Sarmatia",
    "skythien": "Scythia",
    "syrien": "Syria",
    "thrakien": "Thrace",
    "thrakiens": "Thrace",
    "drangiane": "Drangiana",
    "margiane": "Margiana",
    "alpen": "Alps",
    "euphrat": "Euphrates",
    "nil": "Nile",
    "euböa": "Euboea",
    "theben": "Thebes",
    "achäer": "Achaeans",
    "achill": "Achilles",
    "kaisers": "Emperor",
    "alexanders": "Alexander's",
    "sachsen": "Saxons",
    "sinen": "Sinae",
    "saken": "Sacae",
    "phoiniker": "Phoenicians",
    "santonen": "Santones",
    "artabrer": "Artabri",
    "setantier": "Setantii",
    "novanten": "Novantae",
    "ganganer": "Gangani",
    "ianganer": "Iangani",
    "täzaler": "Taezali",
    "gabrantoviken": "Gabrantovices",
    "leukosyrer": "Leucosyri",
    "kadusier": "Cadusii",
    "sogdianer": "Sogdians",
    "iamniten": "Iamnitae",
    "gazaier": "Gazaeans",
    "athener": "Athenians",
    "paropanisaden": "Paropanisadae",
    "komeden": "Comedae",
    "komedes": "Comedae",
    "dromos": "Dromos",
    "xi": "XI",
    "xx": "XX",
    "einm": "confluence",
    "ndung": "mouth",
    "mundung": "mouth",
    "toü": "Tou",
    "toüm": "Toum",
    "geüa": "Geua",
    "ninevi": "Nineveh",
    "tierreich": "rich in animals",
    "oase": "oasis",
    "mondgebirge": "Mountains of the Moon",
    "albanien": "Albania",
    "assyrien": "Assyria",
    "babylonien": "Babylonia",
    "hyrkanien": "Hyrcania",
    "iberien": "Iberia",
    "italiens": "Italy",
    "kilikien": "Cilicia",
    "makedonien": "Macedonia",
    "mesopotamien": "Mesopotamia",
    "kolchis": "Colchis",
    "kaukasus": "Caucasus",
    "elefanten": "elephant",
    "durchbruch": "breakthrough",
    "katarakt": "cataract",
    "sirenen": "Sirens'",
    "tapuren": "Tapuri",
    "haff": "lagoon",
    "habicht": "hawk",
    "blei": "lead",
    "stein": "stone",
    "steinerner": "stone",
    "spitzen": "tips",
    "rasende": "raging",
    "breites": "broad",
    "darauffolgendes": "following",
    "tiefer": "deep",
    "goldener": "golden",
    "schwarzer": "black",
    "äusseres": "outer",
    "äusserer": "outer",
    "einer": "a",
    "erster": "first",
    "zweiter": "second",
    "beide": "both",
    "gebrige": "mountains",
    "chelonischer": "Chelonian",
    "diomedische": "Diomedean",
    "elanitischer": "Elanitic",
    "gorditanisches": "Gorditanian",
    "gordyaische": "Gordyaean",
    "hippisches": "Hippic",
    "karpasische": "Carpasian",
    "kaspische": "Caspian",
    "kaspisches": "Caspian",
    "keraunisches": "Ceraunian",
    "kerketischer": "Cercetic",
    "libysche": "Libyan",
    "maisanitischer": "Maesanitic",
    "malischer": "Malian",
    "mesanitischer": "Mesanitic",
    "mysischer": "Mysian",
    "perimulischer": "Perimulic",
    "sarmatische": "Sarmatian",
    "sogdisches": "Sogdian",
    "sugdisches": "Sogdian",
    "syrakusanischer": "Syracusan",
    "titianischer": "Titianic",
    "toronischer": "Toronaic",
    "venedikisches": "Venedic",
    "äthiopische": "Ethiopian",
    "libysches": "Libyan",
    "taurische": "Tauric",
    "klippe": "reef",
    "klippen": "reefs",
    "felsen": "rock",
    "kluft": "chasm",
    "pforten": "gates",
    "region": "region",
    "olymp": "Olympus",
    "phthiotisches": "Phthiotic",
    "amphilochisches": "Amphilochian",
    "ammoniakische": "Ammoniac",
    "skiathische": "Sciathic",
    "tyndarische": "Tyndarian",
    "garamantische": "Garamantian",
    "chelidonische": "Chelidonian",
    "rhosischer": "Rhosic",
    "albanische": "Albanian",
    "syrische": "Syrian",
    "skythisches": "Scythian",
    "chatrische": "Chatrian",
    "ischerei": "Ischerei",
    "ischopolis": "Ischopolis",
}
_NAME_SUFFIXES = (  # hyphen compounds: Vindion-Gebirge -> Vindion Mountains
    (r"[-–]Gebirge\b", " Mountains"),
    (r"[-–]Berge\b", " mountains"),
    (r"-Quellen\b", " sources"),
    (r"-Quelle\b", " source"),
    (r"-Heiligtum\b", " sanctuary"),
    (r"-Tempel\b", " temple"),
    (r"-Ästuar\b", " estuary"),
    (r"-Küste\b", " coast"),
    (r"-Kap\b", " Cape"),
    (r"-See\b", " lake"),
    (r"-Berg\b", " mountain"),
    (r"-Golf\b", " gulf"),
    (r"-Inseln\b", " islands"),
    (r"-Insel\b", " island"),
)
_COMPASS = {"O": "E", "SO": "SE", "NO": "NE"}  # German compass letters that differ in English


def _translate(name: str) -> str:
    """English version of a German descriptive catalogue label (words in ``_WORDS``)."""
    for pat, rep in _NAME_SUFFIXES:
        name = re.sub(pat, rep, name)
    for de, en in _PHRASES:
        name = re.sub(rf"\b{re.escape(de)}\b", en, name, flags=re.I)
    # "vom X her" / "von X her" -> "from (the) X"
    name = re.sub(r"\bvom\b(.*?)\s+her\b", r"from the\1", name)
    name = re.sub(r"\bvon\b(.*?)\s+her\b", r"from\1", name)
    name = re.sub(r"\bder (\w+) heilig\b", r"sacred to \1", name)
    name = re.sub(  # "(NW-Ende)" -> "(NW end)", O = Ost = E
        r"\b([NSWO]{1,2})-Ende\b", lambda m: f"{_COMPASS.get(m.group(1), m.group(1))} end", name
    )
    name = re.sub(r"\b(nördl|südl|östl|westl)\.", r"\1", name)
    name = re.sub(r"\s*\bbzw\.?\s*", " / ", name)
    name = re.sub(r"\bu\. ", "and ", name)
    # "Zipha- (Ziphar-)Gebirge": two names of one feature
    name = re.sub(r"(\w+)- \((\w+)-?\)-?(Gebirge|Gebrige|Insel|Berg)\b", r"\1 / \2-\3", name)

    def word(m: re.Match) -> str:
        w = m.group(0)
        if len(w) == 1 or w.isupper():
            return w  # compass letters and numerals (S, NW, XX)
        en = _WORDS.get(w.lower())
        if en is None:
            return w
        if w.lower() in ("des", "der"):  # "des Herakles" -> "of Herakles", but "of the Inner Sea"
            nxt = re.match(r"\s+([A-Za-zÄÖÜäöüß]+)", m.string[m.end() :])
            if nxt and nxt.group(1)[0].isupper() and nxt.group(1).lower() not in _WORDS:
                en = "of"
        # a capitalised German word that opens the label (or follows "(") keeps the capital
        return en[:1].upper() + en[1:] if w[0].isupper() and en and m.start() == 0 else en

    name = re.sub(r"[A-Za-zÄÖÜäöüß]+", word, name)
    name = re.sub(r"\b(beyond|this side of|south of|north of|west of|east of) of\b", r"\1", name)
    name = re.sub(r"\ba unnamed\b", "an unnamed", name)
    name = re.sub(r"\s+(?=[),])", "", name)
    return re.sub(r"\s+", " ", name).strip()


def readable_name(locality: str, cid: str | None = None) -> str:
    """Readable English label of a catalogue entry (the catalogue names are German; the raw name
    is kept in ``catalogue_locality``): feature suffixes (river mouth, cape, port), ``bzw.`` and
    the German descriptive entries are translated; ``Ästuaria`` is written ``Aestuaria``."""
    name = re.sub(r"\s+", " ", str(locality).replace("*", "")).strip()
    if cid in NAME_BY_ID:
        return NAME_BY_ID[cid]
    if name in NAME_BY_LOCALITY:
        return NAME_BY_LOCALITY[name]
    # "Callipus-Mündung (Calopus-Mündung)": two names of one river mouth
    name = re.sub(r"^(\S+)-Mündung \((\S+)-Mündung\)$", r"\1 / \2 (river mouth)", name)
    name = re.sub(
        r"-Mündung\b( \((\w+)\))?",
        lambda m: (
            " (river mouth"
            + {"westliche": ", western", "östliche": ", eastern"}.get(m.group(2) or "", "")
            + ")"
        ),
        name,
    )
    name = re.sub(r"^Kap (.*)$", r"\1 (cape)", name)
    name = re.sub(r"^(.*)-Hafen$", r"\1 (port)", name)
    name = re.sub(r"^(?:des|der) (.*) \(cape\)$", r"\1 (cape)", name)  # "des Herakles (cape)"
    return _translate(name)


def confidence(m) -> str:
    """certain: the gazetteer's ancient and modern names both agree with the editors;
    probable: one name only, or hand-placed with high confidence; uncertain otherwise or
    when the gazetteer itself marks the identification with '?'."""
    if "?" in str(m.gtitle) or "?" in str(m.modern):
        return "uncertain"
    if m.method == "gaz-both" and m.confidence == "high":
        return "certain"
    if m.confidence == "high" or m.method in ("gaz-anc", "gaz-mod"):
        return "probable"
    return "uncertain"


def build() -> pd.DataFrame:
    cat = pd.read_excel(os.path.join(SRC, "PtolemyCatalogue.xlsx")).set_index("ID")
    matches = pd.read_csv(os.path.join(SRC, "hotham_matches.csv"))
    matches = matches[matches.id.str[:4].isin(PROVINCES)].set_index("id")
    pleiades = pd.read_csv(os.path.join(SRC, "pleiades-places-latest.csv.gz"), low_memory=False)
    pleiades = pleiades.set_index(pleiades.id.astype(str))[["reprLat", "reprLong", "title"]]

    ids98 = pd.read_csv(os.path.join(ROOT, "data", "roman_cities_98_catalogue_ids.csv"))
    mu = pd.read_excel(os.path.join(ROOT, "data", "roman_cities_98_curated_muller.xlsx"))
    mu["City"] = mu.City.str.strip().replace({"ACCINIPO": "ACINIPPO"}).map(original_name)
    mu = mu.merge(ids98[["City", "catalogue_id"]], on="City", how="left", validate="1:1")
    assert mu.catalogue_id.notna().all(), "every original city must have a catalogue id"

    def ptol(cid):
        c = cat.loc[cid]
        return {
            "Ptolemy_Lon_Xi": c.Longitude_Xi,
            "Ptolemy_Lat_Xi": c.Latitude_Xi,
            "Ptolemy_Lon_Omega": c.Longitude_Omega,
            "Ptolemy_Lat_Omega": c.Latitude_Omega,
            "catalogue_locality": c.Locality,
            "editors_modern_name": c.Modern_location,
        }

    rows = []
    for _, r in mu.iterrows():
        cid = r.catalogue_id
        row = {
            "City": r.City,
            "Ptolemy_Lon": r.Ptolemy_Lon,
            "Ptolemy_Lat": r.Ptolemy_Lat,
            "Modern_Lon": r.Modern_Lon,
            "Modern_Lat": r.Modern_Lat,
            "catalogue_id": cid,
            "province": PROVINCES[cid[:4]],
            "place_type": "city",
            "is_island": False,
            "is_original98": True,
            "ptolemy_edition": "muller (original dataset)",
            "ptolemy_source": "roman_cities_98_curated_muller.xlsx",
            "identification_source": "original curated dataset",
            "modern_coord_source": "original curated dataset",
            "confidence": "curated",
        }
        row.update(ptol(cid))
        rows.append(row)

    used = set(mu.catalogue_id)
    for cid, m in matches.iterrows():
        if cid in used:
            continue
        p = ptol(cid)
        xi_ok = pd.notna(p["Ptolemy_Lon_Xi"]) and pd.notna(p["Ptolemy_Lat_Xi"])
        lon, lat = (
            (p["Ptolemy_Lon_Xi"], p["Ptolemy_Lat_Xi"])
            if xi_ok
            else (p["Ptolemy_Lon_Omega"], p["Ptolemy_Lat_Omega"])
        )
        if pd.isna(lon) or pd.isna(lat):
            continue
        mlat, mlon = m.lat, m.lon
        if m.source == "Pleiades":
            pid = str(int(m.gid))
            mlat, mlon = pleiades.loc[pid, "reprLat"], pleiades.loc[pid, "reprLong"]
            ident = f"Pleiades {pid} ({pleiades.loc[pid, 'title']})"
            coord_src = f"Pleiades {pid} (CC BY 3.0)"
        elif m.source == "DARE":
            ident = f"DARE ({m.gtitle})"
            coord_src = "DARE via Hotham 2026 (CC BY-SA)"
        else:
            ident = "editors' identification, hand-placed by Hotham 2026"
            coord_src = "Hotham 2026 hand coordinates, ~5 km (CC BY 4.0)"
        row = {
            "City": readable_name(p["catalogue_locality"], cid),
            "Ptolemy_Lon": lon,
            "Ptolemy_Lat": lat,
            "Modern_Lon": mlon,
            "Modern_Lat": mlat,
            "catalogue_id": cid,
            "province": PROVINCES[cid[:4]],
            "place_type": PLACE_TYPES.get(m.ftype, m.ftype),
            "is_island": cid.startswith(ISLAND_SECTIONS),
            "is_original98": False,
            "ptolemy_edition": "Xi" if xi_ok else "Omega (no Xi value)",
            "ptolemy_source": "Grasshoff & Defaux 2019, doi:10.5281/zenodo.3585758 (CC BY 4.0)",
            "identification_source": f"{ident}; match {m.method}/{m.confidence} (Hotham 2026)",
            "modern_coord_source": coord_src,
            "confidence": confidence(m),
        }
        row.update(p)
        rows.append(row)
    df = pd.DataFrame(rows)

    # disagreement between the two recensions (large gaps often mean a copying error)
    df["recension_gap_deg"] = np.hypot(
        df.Ptolemy_Lon_Xi - df.Ptolemy_Lon_Omega, df.Ptolemy_Lat_Xi - df.Ptolemy_Lat_Omega
    ).round(3)

    # new rows that duplicate an original city (same site, same Ptolemaic position)
    orig = df[df.is_original98]
    df["duplicate_of"] = ""
    for i, r in df[~df.is_original98].iterrows():
        d_mod = haversine_km(r.Modern_Lat, r.Modern_Lon, orig.Modern_Lat, orig.Modern_Lon)
        d_pt = np.hypot(orig.Ptolemy_Lon - r.Ptolemy_Lon, orig.Ptolemy_Lat - r.Ptolemy_Lat)
        twin = (d_mod < 5) & (d_pt < 0.34)
        if twin.any():
            df.loc[i, "duplicate_of"] = orig.City[twin].iloc[0]
    return df


def main() -> None:
    fetch()
    df = build()
    df.to_excel(OUT + ".xlsx", index=False)
    df.to_csv(OUT + ".csv", index=False)
    new = df[~df.is_original98]
    print(f"{len(df)} rows: {df.is_original98.sum()} original + {len(new)} new")
    print(pd.crosstab(new.place_type, new.confidence))
    print(f"recension gap >= 0.5 deg: {(new.recension_gap_deg >= 0.5).sum()} new rows")
    print(
        f"islands: {new.is_island.sum()}, duplicates of originals: {(new.duplicate_of != '').sum()}"
    )


if __name__ == "__main__":
    sys.exit(main())
