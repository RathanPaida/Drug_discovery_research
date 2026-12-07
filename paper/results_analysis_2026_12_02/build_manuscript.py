"""Build the manuscript from a single structured source using bundled Python.

No training outputs are changed. The manuscript JSON is the editable text source.
"""
from pathlib import Path
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

ROOT = Path(__file__).resolve().parent
content = json.loads((ROOT / 'manuscript_content.json').read_text(encoding='utf-8'))
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
sec.top_margin = sec.bottom_margin = Inches(0.73)
sec.left_margin = sec.right_margin = Inches(0.78)
sec.footer_distance = Inches(0.32)
for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
    style = doc.styles[name]
    style.font.name = 'Times New Roman'
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for attr in list(fonts.attrib):
        if 'Theme' in attr:
            del fonts.attrib[attr]
    for script in ['ascii','hAnsi','eastAsia','cs']:
        fonts.set(qn('w:'+script),'Times New Roman')
    for border in style.element.xpath('./w:pPr/w:pBdr'):
        border.getparent().remove(border)
    style.font.color.rgb = RGBColor(0,0,0)
    style.paragraph_format.space_after = Pt(6)
    style.paragraph_format.line_spacing = 1.06
normal = doc.styles['Normal']
normal.font.size = Pt(11)
normal.paragraph_format.widow_control = True
doc.styles['Title'].font.size = Pt(20)
doc.styles['Title'].font.bold = True
doc.styles['Title'].paragraph_format.space_after = Pt(9)
doc.styles['Heading 1'].font.size = Pt(13)
doc.styles['Heading 1'].font.bold = True
doc.styles['Heading 1'].paragraph_format.space_before = Pt(9)
doc.styles['Heading 2'].font.size = Pt(11.5)
doc.styles['Heading 2'].font.bold = True
doc.styles['Caption'].font.size = Pt(9)
doc.styles['Caption'].font.italic = False
doc.styles['Caption'].font.bold = False
footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE')
footer._p.append(field)
doc.core_properties.title = content['title']
doc.core_properties.author = content['author']
doc.core_properties.subject = 'Retrospective evaluation of a TNK1 molecular design pipeline'

def paragraph(text,style=None):
    p=doc.add_paragraph(text,style)
    if style is None: p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    return p

def table(item):
    caption=paragraph(item['caption'],'Caption')
    caption.paragraph_format.keep_with_next=True
    t=doc.add_table(rows=1, cols=len(item['headers']))
    t.alignment=WD_TABLE_ALIGNMENT.CENTER
    t.autofit=False
    widths=item.get('widths',[6.71/len(item['headers'])]*len(item['headers']))
    for c,w in zip(t.columns,widths): c.width=Inches(w)
    for c,w,s in zip(t.rows[0].cells,widths,item['headers']):
        c.width=Inches(w); c.text=s
    for row in item['rows']:
        cells=t.add_row().cells
        for c,w,s in zip(cells,widths,row): c.width=Inches(w); c.text=str(s)
    for i,row in enumerate(t.rows):
        trPr=row._tr.get_or_add_trPr()
        cant=OxmlElement('w:cantSplit'); trPr.append(cant)
        if i==0:
            repeat=OxmlElement('w:tblHeader'); trPr.append(repeat)
        for c in row.cells:
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcPr=c._tc.get_or_add_tcPr()
            margins=OxmlElement('w:tcMar')
            for edge in ['top','bottom','left','right']:
                elem=OxmlElement('w:'+edge); elem.set(qn('w:w'),'70'); elem.set(qn('w:type'),'dxa'); margins.append(elem)
            tcPr.append(margins)
            if i==0:
                shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),'E8EDF2'); tcPr.append(shd)
            for p in c.paragraphs:
                p.paragraph_format.space_after=Pt(0)
                p.paragraph_format.line_spacing=1.0
                for run in p.runs:
                    run.font.size=Pt(item.get('font_size',9.3))
                    run.font.bold=(i==0)
    borders=OxmlElement('w:tblBorders')
    for edge in ['top','bottom','insideH']:
        b=OxmlElement('w:'+edge); b.set(qn('w:val'),'single'); b.set(qn('w:sz'),'4'); b.set(qn('w:color'),'BAC3CC'); borders.append(b)
    t._tbl.tblPr.append(borders)
    if item.get('note'):
        p=paragraph(item['note'],'Caption'); p.paragraph_format.space_before=Pt(3)

for page_idx,page in enumerate(content['pages']):
    if page_idx: doc.add_page_break()
    for item in page:
        kind=item['kind']
        if kind=='title': paragraph(item['text'],'Title')
        elif kind=='author':
            p=paragraph(item['text']); p.alignment=WD_ALIGN_PARAGRAPH.LEFT
        elif kind=='h1': doc.add_heading(item['text'],1)
        elif kind=='h2': doc.add_heading(item['text'],2)
        elif kind=='p': paragraph(item['text'])
        elif kind=='table': table(item)
        elif kind=='figure':
            p=doc.add_paragraph(); p.paragraph_format.space_after=Pt(2)
            p.paragraph_format.keep_with_next=True
            p.add_run().add_picture(str(ROOT/item['path']),width=Inches(item.get('width',6.65)))
            paragraph(item['caption'],'Caption')
        elif kind=='ref':
            p=paragraph(item['text']); p.paragraph_format.space_after=Pt(6)
            p.paragraph_format.line_spacing=1.0
            for run in p.runs: run.font.size=Pt(9.5)
        else: raise ValueError(kind)
out=ROOT/'TNK1_pipeline_research_paper.docx'
doc.save(out)
print(out)
print(f"Authored sections: {len(content['pages'])}; paragraphs: {len(doc.paragraphs)}; tables: {len(doc.tables)}")
