from pathlib import Path
from argparse import ArgumentParser
import re
import json
from html import escape
from xml.etree import ElementTree
from fontTools.ttLib import TTFont as FontFile
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer,
    PageBreak, LongTable, TableStyle, KeepTogether, Flowable,
)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.graphics.shapes import Drawing, Rect, Line, String, Polygon, Path as GPath
import fitz

ROOT = Path(__file__).resolve().parents[3]
BRANCH = ROOT / '04_法律问答模型与Agent'
SOURCE = BRANCH / '技术方案.md'
OUTPUT = BRANCH / '法律问答模型与Agent技术方案.pdf'
TITLE = '法律问答模型与Agent技术方案'
SPEC = {}
SPECS = {
    'plan': {
        'source': '技术方案.md', 'output': '法律问答模型与Agent技术方案.pdf',
        'header': '法律问答模型与Agent  |  技术方案 v1.1',
        'footer': '2026-12-31  ·  技术方案与首版工程',
        'subtitle': '官方知识库 · RAG · QLoRA · 受约束的单Agent',
        'lead': '建议路线：先验证检索、追问和引用，再用微调改善稳定的行为问题。',
        'description': '包含目标架构、当前实现、模型与数据规格、评测、资源预算和后续实施路径。',
    },
    'checklist': {
        'source': '实施清单.md', 'output': '法律问答模型与Agent实施清单.pdf',
        'header': '法律问答模型与Agent  |  实施清单 v0.1',
        'footer': '2026-12-31  ·  逐模块内容与验收',
        'subtitle': '已有能力 · 需要补充的内容 · 产物与验收条件',
        'lead': '从首版工程继续：补来源与审阅，建立开发金标准，再接入真实模型。',
        'description': '15个部分覆盖数据、检索、模型、事实、工具、核验、训练、评测和个人试用。',
    },
}
LATIN_PATH = next(Path('/usr/share/fonts/truetype').rglob('DejaVuSans.ttf'))
CJK_PATH = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
CMAPS = {'Latin': FontFile(str(LATIN_PATH)).getBestCmap(), 'CJK': FontFile(str(CJK_PATH)).getBestCmap()}
for name, path in [('Latin', LATIN_PATH), ('CJK', CJK_PATH)]:
    pdfmetrics.registerFont(TTFont(name, str(path)))

INK = colors.HexColor('#263532')
MUTED = colors.HexColor('#596b66')
ACCENT = colors.HexColor('#557b75')
BORDER = colors.HexColor('#cbd3d1')
SURFACE = colors.HexColor('#f7f8f8')
WIDTH, HEIGHT = A4
CONTENT_WIDTH = WIDTH - 88

def font_runs(text):
    runs = []
    for ch in text:
        font = 'Latin' if ord(ch) in CMAPS['Latin'] or ch.isspace() else 'CJK'
        if not ch.isspace() and ord(ch) not in CMAPS[font]:
            raise ValueError(f'No font for {ch!r} U+{ord(ch):04X}')
        if runs and runs[-1][0] == font:
            runs[-1] = (font, runs[-1][1] + ch)
        else:
            runs.append((font, ch))
    return runs

def rich(text):
    return ''.join(f'<font name="{font}">{escape(run)}</font>' for font, run in font_runs(text))

LINKS = re.compile(r'\[([^\]]+)\]\(([^)]+)\)|`([^`]+)`')

def inline(text):
    result = []
    start = 0
    for match in LINKS.finditer(text):
        result.append(rich(text[start:match.start()]))
        if match.group(3) is not None:
            result.append(rich(match.group(3)))
        else:
            label, url = match.group(1), match.group(2)
            result.append(f'<link href="{escape(url, quote=True)}" color="#476b64">{rich(label)}</link>')
        start = match.end()
    result.append(rich(text[start:]))
    return ''.join(result)

BODY = ParagraphStyle('Body', fontName='Latin', fontSize=10.5, leading=16,
                      textColor=INK, wordWrap='CJK', spaceAfter=7.5,
                      allowWidows=0, allowOrphans=0)
HEADING = ParagraphStyle('Chapter', parent=BODY, fontSize=14.4, leading=21,
                         spaceBefore=17, spaceAfter=10, keepWithNext=True, textColor=ACCENT)
CELL = ParagraphStyle('Cell', parent=BODY, fontSize=9.4, leading=14.1, spaceAfter=0)
CELL_HEAD = ParagraphStyle('CellHead', parent=CELL, textColor=ACCENT)
CODE = ParagraphStyle('Code', parent=BODY, fontSize=9, leading=13.7, spaceAfter=0)
CAPTION = ParagraphStyle('Caption', parent=BODY, fontSize=9.2, leading=14, textColor=MUTED,
                         alignment=1, spaceAfter=10)
TOC_STYLE = ParagraphStyle('TOCItem', parent=BODY, fontSize=11, leading=18,
                           leftIndent=0, rightIndent=24, spaceAfter=9)

def draw_runs(canvas, x, y, text, size=9, color=MUTED, align='left'):
    runs = font_runs(text)
    total = sum(pdfmetrics.stringWidth(t, f, size) for f, t in runs)
    if align == 'right':
        x -= total
    elif align == 'center':
        x -= total / 2
    canvas.setFillColor(color)
    for font, run in runs:
        canvas.setFont(font, size)
        canvas.drawString(x, y, run)
        x += pdfmetrics.stringWidth(run, font, size)

def furniture(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        draw_runs(canvas, 44, HEIGHT - 29, SPEC['header'], 8.5)
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(.5)
        canvas.line(44, HEIGHT - 38, WIDTH - 44, HEIGHT - 38)
    draw_runs(canvas, 44, 25, SPEC['footer'], 8.5)
    draw_runs(canvas, WIDTH - 44, 25, f'第 {doc.page} 页', 8.5, align='right')
    canvas.restoreState()

class PlanDocument(BaseDocTemplate):
    def afterFlowable(self, flowable):
        record = getattr(flowable, '_toc_record', None)
        if record:
            title, key = record
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title, key, level=0, closed=False)
            self.notify('TOCEntry', (0, rich(title), self.page, key))

def drawing_text(drawing, x, y, text, size, color=INK):
    runs = font_runs(text)
    full_width = sum(pdfmetrics.stringWidth(t, f, size) for f, t in runs)
    cursor = x - full_width / 2
    for font, run in runs:
        drawing.add(String(cursor, y, run, fontName=font, fontSize=size, fillColor=color))
        cursor += pdfmetrics.stringWidth(run, font, size)

def diagram():
    drawing = Drawing(720, 330)
    def convert(x, y):
        return x, 330-y
    def edge(points):
        path = GPath(strokeColor=MUTED, strokeWidth=1.5, fillColor=None)
        path.moveTo(*convert(*points[0]))
        for point in points[1:]:
            path.lineTo(*convert(*point))
        drawing.add(path)
        (px, py), (tx, ty) = points[-2:]
        if abs(tx-px) > abs(ty-py):
            drawing.add(Polygon([tx,330-ty,tx-7,330-ty+3,tx-7,330-ty-3], fillColor=MUTED, strokeColor=None))
        else:
            down = 1 if ty > py else -1
            drawing.add(Polygon([tx,330-ty,tx-3,330-ty+7*down,tx+3,330-ty+7*down], fillColor=MUTED, strokeColor=None))
    edge([(218,85),(285,85)])
    edge([(435,85),(505,85)])
    edge([(590,120),(590,210)])
    edge([(285,210),(285,170),(375,170),(375,120)])
    edge([(365,245),(413,245),(413,170),(570,170),(570,120)])
    nodes = [
        (48,50,170,'个人问题与事实','所在地、日期、证据',False),
        (285,50,150,'受约束的Agent','追问、检索、分析',False),
        (505,50,165,'引用核验','整条、版本、结论支持',True),
        (175,210,190,'官方知识库','法条与案例，保留版本',False),
        (475,210,195,'可追溯的回答','依据、行动、待确认事实',False),
    ]
    for x,y,w,title,caption,focus in nodes:
        drawing.add(Rect(x,330-y-70,w,70,rx=8,ry=8,fillColor=SURFACE,
                         strokeColor=ACCENT if focus else BORDER,strokeWidth=2.5 if focus else 1.5))
        drawing_text(drawing,x+w/2,330-y-28,title,15,ACCENT if focus else INK)
        drawing_text(drawing,x+w/2,330-y-52,caption,13,MUTED)
    scale = CONTENT_WIDTH / 720
    drawing.scale(scale,scale)
    drawing.width = CONTENT_WIDTH
    drawing.height = 330*scale
    return [drawing, Paragraph(rich('系统架构示意：引用核验独立读取官方原文与版本。'),CAPTION)]

def column_fractions(headers):
    first = headers[0]
    count = len(headers)
    if first == '编号': return [.07,.43,.50]
    if first == '实验': return [.25,.32,.11,.22,.10]
    if first == '指标': return [.29,.48,.23]
    if first == '主分组': return [.26,.14,.60]
    if first == '阶段': return [.16,.10,.46,.28]
    if first == '路线': return [.17,.25,.38,.20]
    if count == 2: return [.26,.74]
    if first == '资产': return [.23,.30,.47]
    if first == '工具': return [.24,.31,.45]
    if first == '记录': return [.22,.78]
    if count == 3: return [.22,.33,.45]
    return [1/count] * count

def table(rows):
    headers = rows[0]
    fractions = column_fractions(headers)
    if len(fractions) != len(headers):
        raise ValueError(headers)
    data = [[Paragraph(inline(cell),CELL_HEAD if i==0 else CELL) for cell in row]
            for i,row in enumerate(rows)]
    result = LongTable(data,colWidths=[CONTENT_WIDTH*v for v in fractions],repeatRows=1,
                       splitByRow=1,splitInRow=1,spaceBefore=3,spaceAfter=11)
    result.setStyle(TableStyle([
        ('VALIGN',(0,0),(-1,-1),'TOP'),
        ('BACKGROUND',(0,0),(-1,0),SURFACE),
        ('LINEBELOW',(0,0),(-1,0),.7,ACCENT),
        ('LINEBELOW',(0,1),(-1,-1),.35,BORDER),
        ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
        ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
    ]))
    return result

def parse_body(lines):
    result = []
    i = 0
    chapter = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('## '):
            chapter += 1
            title = line[3:]
            paragraph = Paragraph(rich(title),HEADING)
            paragraph._toc_record = (title,f'chapter_{chapter:02}')
            result.append(paragraph)
            i += 1
        elif line.startswith('!['):
            result.extend(diagram())
            i += 1
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [s.strip() for s in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',cell) for cell in cells):
                    rows.append(cells)
                i += 1
            if any(len(row)!=len(rows[0]) for row in rows):
                raise ValueError('Malformed table')
            result.append(table(rows))
        elif line.startswith('```'):
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith('```'):
                raw = lines[i]
                leading = len(raw)-len(raw.lstrip())
                code.append('&#160;'*leading+rich(raw.lstrip()))
                i += 1
            i += 1
            block = LongTable([[Paragraph('<br/>'.join(code),CODE)]],colWidths=[CONTENT_WIDTH],splitInRow=1,
                              spaceBefore=3,spaceAfter=10)
            block.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),SURFACE),
                         ('BOX',(0,0),(-1,-1),.35,BORDER),
                         ('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),
                         ('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),9)]))
            result.append(block)
        else:
            result.append(Paragraph(inline(line),BODY))
            i += 1
    return result

def build_document(key):
    global SOURCE, OUTPUT, TITLE, SPEC
    SPEC = SPECS[key]
    SOURCE = BRANCH / SPEC['source']
    OUTPUT = BRANCH / SPEC['output']
    text = SOURCE.read_text(encoding='utf-8')
    TITLE = text.splitlines()[0].removeprefix('# ')

    lines = text.splitlines()
    body_start = next(i for i,line in enumerate(lines) if line.startswith('## '))
    all_chars = text+'系统架构示意：引用核验独立读取官方原文与版本。'
    font_runs(all_chars)
    ElementTree.parse(BRANCH/'assets/系统架构.svg')
    cover_title = ParagraphStyle('CoverTitle',parent=BODY,fontSize=28,leading=41,spaceAfter=20)
    cover_sub = ParagraphStyle('CoverSub',parent=BODY,fontSize=14,leading=22,textColor=ACCENT,spaceAfter=26)
    story = [Spacer(1,91),Paragraph(rich(TITLE),cover_title),
             Paragraph(rich(SPEC['subtitle']),cover_sub)]
    for line in lines[1:body_start]:
        if line.strip(): story.append(Paragraph(inline(line.strip()),BODY))
    story.extend([Spacer(1,25),Paragraph(rich(SPEC['lead']),cover_sub),
                  Paragraph(rich(SPEC['description']),BODY),PageBreak()])
    story.append(Paragraph(rich('目录'),HEADING))
    toc = TableOfContents()
    toc.levelStyles = [TOC_STYLE]
    story.extend([toc,PageBreak()])
    story.extend(parse_body(lines[body_start:]))
    doc = PlanDocument(str(OUTPUT),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=53,bottomMargin=43,
                       title=TITLE,author='法律学习知识库')
    frame = Frame(44,43,CONTENT_WIDTH,HEIGHT-96,id='main',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
    doc.addPageTemplates(PageTemplate(id='regular',frames=[frame],onPage=furniture))
    doc.multiBuild(story)
    pdf = fitz.open(OUTPUT)
    stats = {'pdf':str(OUTPUT),'pages':len(pdf),'bookmarks':len(pdf.get_toc()),
             'external_links':sum(link.get('kind')==fitz.LINK_URI for page in pdf for link in page.get_links()),
             'bytes':OUTPUT.stat().st_size,'page_characters':[len(page.get_text()) for page in pdf]}
    stats_dir = BRANCH / 'legal_qa/runtime/documents'
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / (key + '-render.json')).write_text(json.dumps(stats,ensure_ascii=False,indent=2), encoding='utf-8')

    print(json.dumps(stats,ensure_ascii=False,indent=2))

def main():
    parser = ArgumentParser(description='Render the plan and implementation checklist PDFs')
    parser.add_argument('--document', choices=['both', *SPECS], default='both')
    args = parser.parse_args()
    for key in SPECS if args.document == 'both' else [args.document]:
        build_document(key)


if __name__ == '__main__':
    main()
