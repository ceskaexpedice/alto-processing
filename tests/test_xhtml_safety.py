"""Regrese ceskaexpedice/alto-processing#1: OCR šum jako "<v'>" nesmí v EPUBu vytvořit značku.

python3 -m unittest discover -s tests
"""
import os
import types
import unittest
import zipfile

from bs4 import BeautifulSoup

from app.core.main_processor import AltoProcessor
from app.services.export_builder import ExportBuilder
from app.services.xhtml_safety import sanitize_html, xml_error

NOISY_TEXTS = ["<v'>", "&gt;", "a < b & c", "<p>nejsem", "značka</h1>"]


def _alto(words):
    strings = "\n".join(
        f'<String CONTENT="{w}" HPOS="{100 + i * 300}" VPOS="100" WIDTH="250" HEIGHT="40"/>'
        for i, w in enumerate(words)
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<alto xmlns="http://www.loc.gov/standards/alto/ns-v3#">
  <Layout><Page WIDTH="2000" HEIGHT="3000" PHYSICAL_IMG_NR="1">
    <PrintSpace>
      <TextBlock ID="b1" HPOS="100" VPOS="100" WIDTH="1800" HEIGHT="40">
        <TextLine HPOS="100" VPOS="100" WIDTH="1800" HEIGHT="40">
{strings}
        </TextLine>
      </TextBlock>
    </PrintSpace>
  </Page></Layout>
</alto>"""


def _escape_attr(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


class OcrTextEscapingTest(unittest.TestCase):
    def test_formatted_text_keeps_ocr_markup_as_text(self):
        alto = _alto([_escape_attr(w) for w in NOISY_TEXTS])
        html = AltoProcessor().get_formatted_text(alto, "test-uuid", 800, 1200)
        soup = BeautifulSoup(html, "html.parser")
        names = {tag.name for tag in soup.find_all(True)}
        self.assertNotIn("v'", names)
        self.assertLessEqual(names, {"p", "h1", "h2", "h3", "small", "div", "note", "br"})
        text = soup.get_text(" ")
        for noisy in ["<v'>", "a < b & c", "<p>nejsem", "značka</h1>"]:
            self.assertIn(noisy, text)


class SanitizerTest(unittest.TestCase):
    def test_unknown_tag_becomes_text(self):
        out = sanitize_html("<h1><v'>&gt;</v'></h1>")
        soup = BeautifulSoup(out, "html.parser")
        self.assertEqual([t.name for t in soup.find_all(True)], ["h1"])
        self.assertEqual(soup.h1.get_text(), "<v'>></v'>")
        self.assertIsNone(xml_error(f"<body>{out}</body>"))

    def test_allowed_tags_stay(self):
        out = sanitize_html('<p><small>malý</small></p><note class="illustration">x</note>')
        self.assertIn("<small>malý</small>", out)
        self.assertIn('<note class="illustration">', out)


class EpubValidityTest(unittest.TestCase):
    def _builder(self):
        builder = ExportBuilder.__new__(ExportBuilder)
        builder.params = types.SimpleNamespace(
            book_title="Šachy", language_hint="cs", book_uuid="uuid:test", current_page_uuid=None,
            authors=["Činčera Josef K (1886-1939) [aut]", "Činčera Josef K (1886-1939) [aut]"],
            llm_agent={},
            metadata={"publisher": "Vydavatel Hrou ku práci", "date": "1923", "ccnb": "cnb000590412",
                      "rights": "public", "source_url": "https://ceskadigitalniknihovna.cz/uuid/uuid:test"},
        )
        builder._epub_log = lambda *a, **k: None
        builder._attach_cover = lambda book: None
        builder._process_illustrations = lambda soup, book: None
        return builder

    def test_epub_with_ocr_noise_is_valid_xml(self):
        # Stav před opravou: značka <v'> přímo v nadpisu (jak ji vytvářel starý generátor).
        document = "<html><body><section><h1><v'>&gt;</v'></h1><p>a &lt; b &amp; c</p></section></body></html>"
        path = self._builder()._build_epub(document)
        try:
            with zipfile.ZipFile(path) as archive:
                chapters = [n for n in archive.namelist() if n.endswith(".xhtml")]
                self.assertTrue(chapters)
                for name in archive.namelist():
                    if name.endswith((".xhtml", ".opf", ".ncx")):
                        self.assertIsNone(xml_error(archive.read(name)), name)
                body = b"".join(archive.read(n) for n in chapters).decode("utf-8")
                self.assertNotIn("<v'>", body)
                self.assertIn("&lt;v'&gt;", body)
        finally:
            os.remove(path)

    def test_epub_metadata(self):
        # ceskaexpedice/alto-processing#2: jeden autor, celý PID, MODS, zdroj, přístupnost
        path = self._builder()._build_epub("<html><body><h1>Šachy</h1><p>text</p></body></html>")
        try:
            with zipfile.ZipFile(path) as archive:
                opf = next(archive.read(n).decode() for n in archive.namelist() if n.endswith(".opf"))
                ncx = next(archive.read(n).decode() for n in archive.namelist() if n.endswith(".ncx"))
        finally:
            os.remove(path)
        self.assertEqual(opf.count("<dc:creator"), 1)
        self.assertIn('<dc:identifier id="id">uuid:test</dc:identifier>', opf)
        self.assertIn('content="uuid:test"', ncx)
        for expected in ["cnb000590412", "<dc:publisher>Vydavatel Hrou ku práci", "<dc:date>1923",
                         "<dc:rights>public", "<dc:source>https://ceskadigitalniknihovna.cz/uuid/uuid:test",
                         'property="dcterms:created"', 'property="dcterms:provenance"',
                         'property="schema:accessibilityFeature">none', 'property="schema:accessibilitySummary"']:
            self.assertIn(expected, opf)
        self.assertNotIn("conformsTo", opf)  # EPUB/a deklarovat až s validací EPUB/a


class EpubCheckTest(unittest.TestCase):
    def test_broken_epub_is_rejected(self):
        from app.services import epub_check
        if not epub_check._available():
            self.skipTest("EPUBCheck není k dispozici (spouštět v obrazu)")
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".epub")
        os.close(fd)
        with zipfile.ZipFile(path, "w") as archive:  # chybí mimetype, container.xml i OPF
            archive.writestr("EPUB/chap_1.xhtml", "<html><body><h1><v'>x</v'></h1></body></html>")
        with self.assertRaises(epub_check.EpubCheckError):
            epub_check.run_epubcheck(path)
        self.assertFalse(os.path.exists(path))  # neplatný soubor se nevydá


if __name__ == "__main__":
    unittest.main()
