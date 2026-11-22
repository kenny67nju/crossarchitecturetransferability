"""Build only the bilingual Journal working manuscript and verify references."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zoneinfo import ZoneInfo
from pypdf import PdfReader
from build_corrected_pdfs import export_part

J=Path(__file__).resolve().parents[1]
P=J/'paper/conference_corrected'
ARCHIVE=J/'paper/archive/pre_auxiliary_20261121'


def assemble(language):
    filename='main_v18.tex' if language=='en' else 'main_v18_zh.tex'
    old=(ARCHIVE/filename).read_text();preamble=old.split('\\begin{document}')[0]
    preamble=preamble[preamble.index('\\documentclass'):]
    preamble=preamble.replace('\\documentclass{article}','\\documentclass[11pt,a4paper]{article}')
    preamble=preamble.replace('\\usepackage[final,main]{neurips_2026}',
        '\\usepackage{natbib}\n\\usepackage[margin=25mm]{geometry}\n\\usepackage{fancyhdr}\n'
        '\\pagestyle{fancy}\n\\fancyhf{}\n\\fancyhead[L]{\\small Journal working manuscript}\n'
        '\\fancyhead[R]{\\small Clean reconstruction}\n\\fancyfoot[C]{\\thepage}\n\\setlength{\\headheight}{15pt}')
    preamble=preamble.replace('\\date{}','\\date{'+('Journal working version -- 21 November 2026' if language=='en' else 'Journal 工作版本 -- 2026 年 11 月 21 日')+'}')
    preamble=preamble.replace('\\usepackage[utf8]{inputenc}\n','')
    preamble+='\n\\setlength{\\emergencystretch}{3em}\n\\raggedbottom\n\\makeatletter\n\\setlength{\\@fptop}{0pt}\n\\setlength{\\@fpsep}{12pt}\n\\setlength{\\@fpbot}{0pt plus 1fil}\n\\makeatother\n\\input{rebuild_numbers}\n'
    (P/filename).write_text('% Journal-only reconstructed manuscript. Original camera-ready is read-only.\n'+preamble+'\n\\begin{document}\n\\input{rebuild_body_'+language+'}\n\\end{document}\n')
    proofs=(ARCHIVE/('proofs_'+language+'.tex')).read_text()
    proofs=proofs.rsplit('\\end{proof}',1)[0]+'\\end{proof}\n'
    if language=='en':
        proofs=proofs.replace('The required moments are finite', 'Gaussian spectral-norm concentration also bounds the largest empirical eigenvalue almost surely for fixed positive aspect ratio. Thus the continuous functions $\\sqrt{x}$ and $\\sqrt{x}\\log x$ are evaluated on an eventually bounded interval, which justifies passage from weak convergence to these empirical moments. The required limiting moments are finite')
    else:
        proofs=proofs.replace('对任意固定正长宽比，上述矩均有限', '高斯谱范数集中性还保证固定正长宽比下最大经验特征值几乎处处最终有界。因此，连续函数 $\\sqrt{x}$ 与 $\\sqrt{x}\\log x$ 位于最终有界的区间上，可以由弱收敛得到相应经验矩的收敛。对任意固定正长宽比，上述极限矩均有限')
    (P/('rebuild_proofs_'+language+'.tex')).write_text(proofs)


def run(command,cwd,stage,name,env):
    result=subprocess.run(command,cwd=cwd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (stage/name).write_text(result.stdout)
    if result.returncode:raise RuntimeError(result.stdout[-3500:])


def main():
    a=argparse.ArgumentParser();a.add_argument('--language',choices=['en','zh','both'],default='both');a.add_argument('--draft',action='store_true');args=a.parse_args()
    if not args.draft:
        audit=J/'results/independent_reference_20261121/audit.json'
        assert audit.exists() and json.loads(audit.read_text())['passed'],'independent reference audit not complete'
        for language in ['en','zh']:
            table=(P/'rebuild_tables'/('independent_reference_'+language+'.tex')).read_text()
            assert 'Pending completion' not in table and 'computation in progress' not in table
            assert (P/('independent_reference_result_'+language+'.tex')).read_text().strip().startswith(('At reference','在完整'))
    final=J/'results/pdf_drafts' if args.draft else P
    final.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ);env['BIBINPUTS']=str(P)+os.pathsep+env.get('BIBINPUTS','')
    results=[]
    stage_root=J/'results/recomputed_pdf_builds';stage_root.mkdir(exist_ok=True)
    overview=Path(tempfile.mkdtemp(prefix='overview-',dir=stage_root))
    run(['xelatex','-interaction=nonstopmode','-halt-on-error',f'-output-directory={overview.resolve()}','fig_method_overview.tex'],P,overview,'build.txt',env)
    shutil.copy2(overview/'fig_method_overview.pdf',P/'fig_method_overview.pdf')
    for language in (['en','zh'] if args.language=='both' else [args.language]):
        assemble(language);stem='main_v18' if language=='en' else 'main_v18_zh'
        stage=Path(tempfile.mkdtemp(prefix=language+'-',dir=stage_root))
        latex=['xelatex','-interaction=nonstopmode','-halt-on-error',f'-output-directory={stage.resolve()}',stem+'.tex']
        run(latex,P,stage,'pass1.txt',env);run(['bibtex',stem],stage,stage,'bibtex.txt',env)
        for i in range(2,5):run(latex,P,stage,'pass%d.txt'%i,env)
        log=(stage/(stem+'.log')).read_text(errors='replace')
        forbidden=['There were undefined references','There were undefined citations','multiply defined','Missing character:']
        for error in forbidden:
            assert error not in log,(error,str(stage))
        if not args.draft:assert 'Overfull' not in log,('layout overflow',str(stage))
        pdf=stage/(stem+'.pdf');reader=PdfReader(pdf);text='\n'.join(page.extract_text() or '' for page in reader.pages)
        compact=re.sub(r'\s+','',text)
        assert '0.1499' in compact and '0.0912' in compact and '0.00756' in compact
        if not args.draft:assert 'Pendingcompletion' not in compact
        assert len(reader.pages)>5 and '1273' in text.replace(',','')
        target=final/('Journal_recomputed_'+language+'.pdf');shutil.copy2(pdf,target)
        # Retire stale generated aliases inside Journal, while root paper stays untouched.
        if not args.draft:
            for name in ['Paper06_camera_ready_'+language+'.pdf','Paper06_camera_ready_combined_'+language+'.pdf']:
                shutil.copy2(pdf,P/name)
            aux=(stage/(stem+'.aux')).read_text()
            boundary=re.search(r'\\newlabel\{app:proofs\}\{\{[^}]*\}\{(\d+)\}',aux)
            assert boundary,'appendix boundary missing'
            start=int(boundary.group(1))-1
            export_part(reader,start,len(reader.pages),start,P/('Paper06_supplement_'+language+'.pdf'),target.name)
        results.append(dict(language=language,pages=len(reader.pages),path=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),build_logs=str(stage.resolve()),overfull=[line for line in log.splitlines() if 'Overfull' in line]))
    manifest=dict(built_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),draft=args.draft,outputs=results)
    (final/'PDF_BUILD_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
