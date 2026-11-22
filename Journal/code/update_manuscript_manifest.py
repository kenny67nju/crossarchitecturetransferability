"""Record active Journal sources and update the public-facing local abstracts."""
import hashlib
import json
from pathlib import Path
import re

J=Path(__file__).resolve().parents[1];P=J/'paper/conference_corrected'


def main():
    build=json.loads((P/'PDF_BUILD_MANIFEST.json').read_text());assert not build['draft']
    reference=json.loads((J/'results/independent_reference_20261121/audit.json').read_text());assert reference['passed']
    sources=set()
    def visit(path):
        if path in sources:return
        sources.add(path);text=path.read_text()
        for name in re.findall(r'\\input\{([^}]+)\}',text):visit(P/(name if name.endswith('.tex') else name+'.tex'))
        for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',text):sources.add(P/name)
    for filename in ['main_v18.tex','main_v18_zh.tex']:visit(P/filename)
    sources.update([P/'references.bib',P/'fig_method_overview.tex'])
    numbers=dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]+)\}',(P/'rebuild_numbers.tex').read_text()))
    abstracts=[]
    for language,label in [('en','English'),('zh','中文')]:
        body=(P/('rebuild_body_'+language+'.tex')).read_text()
        abstract=body.split('\\begin{abstract}',1)[1].split('\\end{abstract}',1)[0].strip()
        for key,value in numbers.items():abstract=abstract.replace('\\'+key,value)
        abstract=abstract.replace(r'\SSRdag','SSR‡').replace(r'\%','%').replace('\\ ',' ')
        abstracts.append('## '+label+'\n\n'+abstract+'\n')
    (P/'ABSTRACT.md').write_text('# Journal clean-rebuild abstract\n\n'+ '\n'.join(abstracts))
    active={str(path.relative_to(P)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(sources)}
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (J/'code').glob('*.py') if p.name in ['auxiliary_rebuild.py','summarize_auxiliary.py','independent_reference.py','parallel_reference_queue.py','audit_independent_reference.py','audit_auxiliary_results.py','build_auxiliary_assets.py','build_reference_assets.py','build_recomputed_papers.py','scoring.py','disco_aux.py','mirror_transport.py']}
    manifest=dict(version='Journal clean reconstruction with auxiliary experiments',built_at=build['built_at'],
                  active_sources=active,code_sha256=code,pdfs=build['outputs'],
                  original_camera_ready='Read-only; checked against Journal/results/original_camera_ready_integrity_20261121.json',
                  previous_journal_copy='../archive/pre_auxiliary_20261121',
                  historical_support_files_not_used=['p0_tables/','checklist.tex','checklist_zh.tex','neurips_2026.sty'],
                  data_evidence=['../../results/rebuild_20261121_local','../../results/auxiliary_20261121','../../results/independent_reference_20261121'])
    (P/'REBUILD_SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (P/'README.md').write_text('''# 当前 Journal 论文副本

当前可读版本：`Journal_recomputed_en.pdf` 和 `Journal_recomputed_zh.pdf`。本目录的 `Paper06_camera_ready_*` PDF 名称仅作为旧路径兼容别名，内容同样为新的 Journal 工作稿；仓库根目录原 camera-ready 未修改。

论文已按完整主实验、两阶段筛选、参考集与独立抽样、k、谱截断、校正形式、UID、去 VGG、DiSCO 和协方差对照更新。主比较成立，但部分辅助优势未复现，正文已相应收窄。目标期刊尚未指定，当前采用中性文章排版。

入口源文件为 `main_v18.tex`、`main_v18_zh.tex`；正文在 `rebuild_body_en.tex`、`rebuild_body_zh.tex`，数值来自 `rebuild_numbers.tex` 和 `rebuild_tables/`。`REBUILD_SOURCE_MANIFEST.json` 列出实际使用的全部源文件、图表和哈希。

构建顺序：`Journal/code/build_auxiliary_assets.py`、`Journal/code/build_reference_assets.py`、`Journal/code/build_recomputed_papers.py`。PDF 构建需要 XeLaTeX、BibTeX、pypdf，并以完成的独立参考审计为前提。旧 `build_corrected_pdfs.py` 入口已转发至新构建器。

`p0_tables/`、旧会议 checklist 和会议样式文件仅为未参与新构建的历史支持文件。旧 Journal 副本的完整快照在 `../archive/pre_auxiliary_20261121/`；请勿将这些旧表混入新版。原始复制来源记录 `SOURCE_MANIFEST.json` 作为历史记录保留。

完整结果与变化说明见 `../../notes/AUXILIARY_RESULTS_AND_MANUSCRIPT_20261121.md`。新旧数值的差异包含重新提取、预处理、权重解析和 LP 的影响，不是仅修改一个评分函数的控制实验。
''')
    print('ACTIVE_SOURCE_MANIFEST',len(active),'files')


if __name__=='__main__':main()
