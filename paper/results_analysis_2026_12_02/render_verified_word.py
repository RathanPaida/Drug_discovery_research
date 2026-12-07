"""Use the skill renderer's rasterization with a native Word PDF export.

The Windows runtime has no bundled LibreOffice. export_word_pdf.ps1 performs
the actual DOCX rendering in Word; this adapter supplies that PDF to the
packaged render_docx.py rasterizer. It does not reconstruct the document.
"""
from pathlib import Path
import importlib.util
import shutil
ROOT=Path(__file__).resolve().parent
helper=Path(r'C:\Users\paida\.codex\plugins\cache\openai-primary-runtime\documents\26.1130.10127\skills\documents\render_docx.py')
spec=importlib.util.spec_from_file_location('skill_render_docx',helper)
renderer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
def word_export(doc_path,user_profile,convert_tmp_dir,stem,verbose):
    source=Path(doc_path).with_suffix('.pdf')
    if not source.exists() or source.stat().st_mtime<Path(doc_path).stat().st_mtime:
        raise RuntimeError('Missing or stale native Word PDF export')
    dest=Path(convert_tmp_dir)/(stem+'.pdf')
    shutil.copy2(source,dest)
    return str(dest),'Rendered by Microsoft Word ExportAsFixedFormat'
renderer.convert_to_pdf=word_export
for page in renderer.rasterize(str(ROOT/'TNK1_pipeline_research_paper.docx'),str(ROOT/'qa_pages'),110,False,False):
    print(page)
