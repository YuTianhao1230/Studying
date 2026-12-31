"""Check document text, links, outlines and embedded fonts; render review sheets."""

from pathlib import Path
from urllib.parse import unquote
import json
import math
import re

import fitz
from PIL import Image, ImageDraw
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[3]
BRANCH = ROOT / '04_法律问答模型与Agent'
ARTIFACTS = BRANCH / 'legal_qa/runtime/documents'
LINK = re.compile(r'!?\[([^\]]+)\]\(([^)]+)\)')
DOCUMENTS = [('技术方案.md', '法律问答模型与Agent技术方案.pdf'),
             ('实施清单.md', '法律问答模型与Agent实施清单.pdf')]


def compact(text):
    return re.sub(r'\s+', '', text)


def plain(text):
    return LINK.sub(lambda match: match.group(1), text).replace('`', '')


def expected_fragments(source):
    fragments = []
    for raw in source.splitlines():
        line = raw.strip()
        if not line or line.startswith('```') or line.startswith('!['):
            continue
        if line.startswith('|'):
            cells = [cell.strip() for cell in line.strip('|').split('|')]
            if all(re.fullmatch(r':?-+:?', cell) for cell in cells):
                continue
            fragments.extend(plain(cell) for cell in cells)
        else:
            fragments.append(plain(re.sub(r'^#{1,6} ', '', line)))
    return fragments


def check_markdown(path):
    source = path.read_text(encoding='utf-8')
    errors = []
    if len(re.findall(r'^# ', source, re.M)) != 1:
        errors.append('h1_count')
    if any(line.rstrip() != line for line in source.splitlines()):
        errors.append('trailing_whitespace')
    previous = 0
    for match in re.finditer(r'^(#{1,6}) ', source, re.M):
        level = len(match.group(1))
        if previous and level > previous + 1:
            errors.append('heading_jump')
        previous = level
    for match in LINK.finditer(source):
        url = match.group(2)
        if '://' not in url and not url.startswith('#'):
            target = path.parent / unquote(url.split('#')[0])
            if not target.exists():
                errors.append('broken_link:' + url)
    return {'path': str(path.relative_to(ROOT)), 'errors': errors}


def check_pdf(md_name, pdf_name):
    source = (BRANCH / md_name).read_text(encoding='utf-8')
    pdf_path = BRANCH / pdf_name
    errors = []
    with fitz.open(pdf_path) as doc:
        text = compact(''.join(page.get_text() for page in doc))
        fragments = expected_fragments(source)
        missing = [chunk for chunk in fragments if compact(chunk) not in text]
        if missing:
            errors.append({'missing_fragments': missing})
        headings = re.findall(r'^## (.+)$', source, re.M)
        toc = doc.get_toc()
        if [entry[1] for entry in toc] != headings:
            errors.append('outline_mismatch')
        for _, title, page_number in toc:
            if compact(title) not in compact(doc[page_number - 1].get_text()):
                errors.append('bookmark_destination:' + title)
        pdf_urls = [link['uri'] for page in doc for link in page.get_links()
                    if link.get('kind') == fitz.LINK_URI and link.get('uri', '').startswith('https://')]
        md_urls = [match.group(2) for match in LINK.finditer(source)
                   if match.group(2).startswith('https://')]
        if sorted(pdf_urls) != sorted(md_urls):
            errors.append('external_links_mismatch')
        fonts = set()
        for page in doc:
            if len(page.get_text().strip()) < 100:
                errors.append('sparse_page:' + str(page.number + 1))
            for link in page.get_links():
                if link.get('kind') == fitz.LINK_GOTO and not 0 <= link.get('page', -1) < len(doc):
                    errors.append('invalid_internal_link')
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines', []):
                    for span in line['spans']:
                        fonts.add(span['font'])
                        x0, y0, x1, y1 = span['bbox']
                        if x0 < 0 or y0 < 0 or x1 > page.rect.width + .5 or y1 > page.rect.height + .5:
                            errors.append({'outside_page': page.number + 1, 'text': span['text']})
        embedded = {}
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            for reference in page['/Resources']['/Font'].values():
                font = reference.get_object()
                base = str(font.get('/BaseFont', ''))
                if 'DejaVuSans' in base or 'DroidSansFallback' in base:
                    descriptor = font.get('/FontDescriptor').get_object()
                    embedded[base] = any(key in descriptor for key in ('/FontFile', '/FontFile2', '/FontFile3'))
        if not any('DejaVuSans' in key for key in embedded) or not any('DroidSansFallback' in key for key in embedded) or not all(embedded.values()):
            errors.append('fonts_not_embedded')
        selected = sorted({1, 2, max(3, len(doc) // 3), max(3, 2 * len(doc) // 3), len(doc) - 1, len(doc)})
        selected = [number for number in selected if 1 <= number <= len(doc)]
        sheet = Image.new('RGB', (928, math.ceil(len(selected) / 2) * 657), '#e8edeb')
        stem = Path(md_name).stem
        for index, number in enumerate(selected):
            pix = doc[number - 1].get_pixmap(matrix=fitz.Matrix(1.1, 1.1), alpha=False)
            picture = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
            picture.thumbnail((440, 625))
            tile = Image.new('RGB', (464, 657), '#e8edeb')
            tile.paste(picture, ((464 - picture.width) // 2, 12))
            ImageDraw.Draw(tile).text((12, 638), 'Page ' + str(number), fill='#263532')
            sheet.paste(tile, ((index % 2) * 464, (index // 2) * 657))
            if number not in (1, 2):
                doc[number - 1].get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).save(str(ARTIFACTS / (stem + '-page-' + str(number) + '.png')))
        sheet_path = ARTIFACTS / (stem + '-contact-sheet.png')
        sheet.save(sheet_path)
        return {'pdf': pdf_name, 'pages': len(doc), 'body_fragments_checked': len(fragments),
                'missing_body_fragments': len(missing), 'bookmarks': len(toc),
                'external_links': len(pdf_urls), 'used_fonts': sorted(fonts),
                'font_embedding': embedded, 'errors': errors, 'contact_sheet': str(sheet_path)}


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / 'README.md', *sorted(BRANCH.rglob('*.md'))]
    markdown = [check_markdown(path) for path in paths if '/runtime/' not in str(path)]
    documents = [check_pdf(*pair) for pair in DOCUMENTS]
    passed = not any(result['errors'] for result in [*markdown, *documents])
    report = {'date': '2026-12-31', 'scope': '文档与PDF完整性核验，不评定法律正确性或模型效果',
              'passed': passed, 'markdown': markdown, 'documents': documents}
    output = ARTIFACTS / 'verification.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
