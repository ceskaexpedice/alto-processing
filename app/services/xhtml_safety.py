"""Ochrana exportu před neplatným (X)HTML (ceskaexpedice/alto-processing#1).

Za značky se považují jen elementy, které generátor sám vytváří. Cokoli jiného, co
v textu vypadá jako značka (OCR šum typu ``<v'>``), zůstane zachováno jako text.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from html import escape
from typing import Optional, Tuple

from bs4 import BeautifulSoup, NavigableString, Tag

# Elementy, které vytváří main_processor, export_builder a obal kapitoly EPUBu.
ALLOWED_TAGS = frozenset({
    "html", "head", "body", "meta", "title", "section",
    "div", "p", "h1", "h2", "h3", "small", "note", "blockquote", "br",
    "figure", "img", "li", "ul", "ol", "span", "b", "i", "em", "strong", "sup", "sub",
})


def _tag_as_text(tag: Tag) -> Tuple[str, str]:
    attrs = []
    for key, value in (tag.attrs or {}).items():
        if isinstance(value, (list, tuple)):
            value = " ".join(value)
        attrs.append(f'{key}="{value}"' if value not in (None, "") else str(key))
    opening = f"<{tag.name}{' ' + ' '.join(attrs) if attrs else ''}>"
    closing = f"</{tag.name}>" if tag.contents else ""
    return opening, closing


def sanitize_soup(soup: BeautifulSoup) -> int:
    """Nahradí nepovolené značky jejich textovou podobou. Vrací počet nahrazených značek."""
    replaced = 0
    # Odspodu, aby se vnořené nepovolené značky zpracovaly dřív než jejich rodiče.
    for tag in reversed(soup.find_all(True)):
        name = (tag.name or "").lower()
        if name in ALLOWED_TAGS:
            continue
        opening, closing = _tag_as_text(tag)
        tag.insert_before(NavigableString(opening))
        if closing:
            tag.insert_after(NavigableString(closing))
        tag.unwrap()
        replaced += 1
    return replaced


def sanitize_html(markup: str) -> str:
    soup = BeautifulSoup(markup or "", "html.parser")
    sanitize_soup(soup)
    return soup.decode()


def xml_error(document: bytes | str) -> Optional[str]:
    """Vrátí popis chyby, pokud dokument není platné XML, jinak None."""
    try:
        ET.fromstring(document)
    except ET.ParseError as exc:
        return str(exc)
    return None


def plain_text_paragraphs(markup: str) -> str:
    """Nouzový obsah kapitoly: jen escapovaný text po odstavcích."""
    soup = BeautifulSoup(markup or "", "html.parser")
    lines = [line.strip() for line in soup.get_text("\n").splitlines()]
    return "".join(f"<p>{escape(line, quote=False)}</p>" for line in lines if line)
