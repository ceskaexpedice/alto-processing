"""Kontrola hotového EPUBu oficiálním EPUBCheckem (W3C), ceskaexpedice/alto-processing#2.

Export s chybou nebo fatální chybou se nevydá. Varování se jen zalogují.
Bez Javy nebo jaru (lokální vývoj mimo Docker) se kontrola přeskočí s varováním,
pokud není APL_EPUBCHECK_REQUIRED=true (v obrazu je; proměnné mají předponu APL_ kvůli shodě s alto-processing-lite).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess

logger = logging.getLogger("apl.epubcheck")

EPUBCHECK_JAR = os.getenv("APL_EPUBCHECK_JAR", "/opt/epubcheck/epubcheck.jar")
EPUBCHECK_TIMEOUT = int(os.getenv("APL_EPUBCHECK_TIMEOUT", "300"))
EPUBCHECK_REQUIRED = os.getenv("APL_EPUBCHECK_REQUIRED", "false").strip().lower() in {"1", "true", "yes"}
MAX_REPORTED = 5


class EpubCheckError(RuntimeError):
    pass


def _available() -> bool:
    return bool(shutil.which("java")) and os.path.isfile(EPUBCHECK_JAR)


def run_epubcheck(path: str) -> dict:
    """Zkontroluje EPUB. Vrací souhrn {fatals, errors, warnings}; při chybě smaže soubor a vyhodí výjimku."""
    if not _available():
        if EPUBCHECK_REQUIRED:
            raise EpubCheckError(f"EPUBCheck není k dispozici ({EPUBCHECK_JAR}, java)")
        logger.warning("EPUBCheck není k dispozici, kontrolu přeskakuji")
        return {}
    try:
        proc = subprocess.run(
            ["java", "-Xmx512m", "-Xss4m", "-jar", EPUBCHECK_JAR, "--json", "-", "-q", path],
            capture_output=True, text=True, timeout=EPUBCHECK_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise EpubCheckError(f"EPUBCheck nedoběhl do {EPUBCHECK_TIMEOUT} s") from exc
    try:
        report = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise EpubCheckError(f"EPUBCheck vrátil nečitelný výstup: {(proc.stderr or proc.stdout)[:300]}") from exc

    messages = report.get("messages") or []
    counts = {"fatals": 0, "errors": 0, "warnings": 0}
    problems = []
    for message in messages:
        severity = (message.get("severity") or "").upper()
        key = {"FATAL": "fatals", "ERROR": "errors", "WARNING": "warnings"}.get(severity)
        if not key:
            continue
        counts[key] += 1
        location = (message.get("locations") or [{}])[0]
        problems.append(f"{severity} {message.get('ID')}: {message.get('message')} ({location.get('path', '')})")

    if counts["fatals"] or counts["errors"]:
        try:
            os.remove(path)
        except OSError:
            pass
        raise EpubCheckError(
            f"EPUB neprošel EPUBCheckem ({counts['fatals']} fatálních, {counts['errors']} chyb): "
            + "; ".join(problems[:MAX_REPORTED])
        )
    if counts["warnings"]:
        logger.warning("EPUBCheck: %d varování: %s", counts["warnings"], "; ".join(problems[:MAX_REPORTED]))
    else:
        logger.info("EPUBCheck: bez chyb a varování")
    return counts
