"""Create the evidence-based bilingual-experiment comparison report in Chinese."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import csv
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

J=Path(__file__).resolve().parents[1];C=J/'results/published_comparison_20261122';A=J/'results/auxiliary_20261121';R=J/'results/second_review_20261122'
OUT=J/'notes/新旧实验对比与代码核查报告_20261122.docx'
def readcsv(path):
    with path.open() as f:return list(csv.DictReader(f))
def f(v,n=4):return f'{float(v):.{n}f}'

def main():
    audit=json.loads((R/'review_summary.json').read_text());derived=json.loads((C/'independent_derived_audit.json').read_text())
    assert audit['passed'] and derived['passed']
    assert audit['code_sha256']['second_review_20261122.py']==hashlib.sha256((J/'code/second_review_20261122.py').read_bytes()).hexdigest()
    pools={r['pool']:r for r in readcsv(C/'pool_summary.csv')};mainrows=readcsv(C/'all_22_units.csv')
    stages={r['method']:r for r in readcsv(A/'two_stage_summary.csv')}
    report=Document();sec=report.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=Cm(1.9);sec.bottom_margin=Cm(1.8);sec.left_margin=Cm(2);sec.right_margin=Cm(2)
    styles=report.styles
    for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
        style=styles[name];style.font.name='Arial';style.font.color.rgb=RGBColor(0,0,0)
        style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Songti SC')
    styles['Normal'].font.size=Pt(11);styles['Normal'].paragraph_format.line_spacing=1.16
    styles['Normal'].paragraph_format.space_after=Pt(6)
    styles['Title'].font.size=Pt(23);styles['Title'].paragraph_format.space_after=Pt(13)
    styles['Heading 1'].font.size=Pt(16);styles['Heading 1'].paragraph_format.space_after=Pt(10)
    styles['Heading 2'].font.size=Pt(12);styles['Heading 2'].paragraph_format.space_before=Pt(8)
    for name in ['Title','Heading 1','Heading 2']:
        styles[name].element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Heiti SC')
    footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
    def para(text,bold=False,small=False):
        p=report.add_paragraph();run=p.add_run(text);run.bold=bold
        if small:run.font.size=Pt(9)
        return p
    def heading(text):report.add_heading(text,level=2)
    def page(title):report.add_page_break();report.add_heading(title,level=1)
    def table(headers,rows,widths=None,size=10):
        t=report.add_table(rows=1,cols=len(headers));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
        widths=widths or [17/len(headers)]*len(headers)
        for col,w in zip(t.columns,widths):col.width=Cm(w)
        borders=OxmlElement('w:tblBorders')
        for side in ['top','left','bottom','right','insideH','insideV']:
            x=OxmlElement('w:'+side);x.set(qn('w:val'),'single');x.set(qn('w:sz'),'4');x.set(qn('w:color'),'D9D9D9');borders.append(x)
        t._tbl.tblPr.append(borders)
        for i,vals in enumerate([headers]+rows):
            cells=t.rows[0].cells if i==0 else t.add_row().cells
            for k,(cell,value,w) in enumerate(zip(cells,vals,widths)):
                cell.width=Cm(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                props=cell._tc.get_or_add_tcPr();m=OxmlElement('w:tcMar')
                for side,v in [('top',65),('bottom',65),('left',90),('right',90)]:
                    el=OxmlElement('w:'+side);el.set(qn('w:w'),str(v));el.set(qn('w:type'),'dxa');m.append(el)
                props.append(m)
                if i==0:
                    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'DCE8F0');props.append(sh)
                p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.05
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if k==0 or len(str(value))>25 else WD_ALIGN_PARAGRAPH.CENTER
                run=p.add_run(str(value));run.font.size=Pt(size);run.bold=i==0
            trpr=t.rows[i]._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trpr.append(cant)
            if i==0:
                repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
        report.add_paragraph().paragraph_format.space_after=Pt(0)
        return t

    report.add_paragraph('新旧实验数据对比\n与代码核查报告',style='Title')
    para('2026 年 11 月 22 日',small=True)
    para('本报告比较正式发表的 camera-ready 论文与 Journal 完整重建结果，并判断新修改的正确性、必要性及其对既有结论的影响。重点覆盖主模型选择结果、两阶段筛选、参考敏感性、对照方法，以及从数据到汇总的实现链条。')
    para('核查结论',bold=True)
    para('SSR 相对 RankMe 的总体平均优势仍获得支持；两阶段质量收益、混合预算强收益及部分辅助排序未在新协议下保持。新增独立复算未发现足以否定当前新主表的计算错误。')
    para('新修改不能一概称为必须。尺度依赖、边界并列约定、错误的基线命名、依赖与图注属于应修正的问题；一次官方预处理和统一 LP 有助于建立清晰基准，但会改变实验协议；参考组合、k 扫描及抽样种子属于新增研究设计。')
    table(['证据层级','当前状态'],[
      ['原结果表及公式','主表可以从保留的逐候选数据复算；多数旧特征来源不能完整恢复'],
      ['新实验完整性','1273 个池记录对应 1177 个实际模型任务单元，完整支持'],
      ['本轮新增验证','全部原始标签与划分核对；510 个 EX 对齐度复算；8 个真实单元独立数值和 LP 复算'],
      ['发表影响','主比较未推翻；局部表述及基线身份问题值得评估正式更正']],[4.3,12.7])
    para('版本边界',bold=True)
    para('原 camera-ready 的中英文源文件、PDF 与 checklist 共六个冻结文件保持原哈希。后续实验、证据和本报告均位于 Journal。新结果是新的可追溯实验协议，不替换已发表历史数据。[S1–S5]')

    page('1 主结果的数值变化')
    para('遗憾值等于同池同任务最优候选 LP 准确率减去所选候选准确率，越低越好。22 个单元按任务单元加权，并非三个池等权；涉及十个不同目标名称，跨池重复的目标按名称聚类。')
    table(['池','原 RankMe','原 SSR','新 RankMe','新 SSR'],[[k,f(pools[k]['rankme_regret_published']),f(pools[k]['ssr_regret_published']),f(pools[k]['rankme_regret_rebuild']),f(pools[k]['ssr_regret_rebuild'])] for k in ['MV','VTAB','EX','Overall']],[3,3.5,3.5,3.5,3.5])
    table(['指标','正式发表版','Journal 重建'],[
      ['SSR 减 RankMe','−0.064545','−0.058621'],['相对遗憾降幅','48.4%','39.1%'],
      ['目标名称聚类 95% CI','[−0.121905, −0.019750]','[−0.114748, −0.013901]'],
      ['bootstrap sign p','0.00194','0.00756'],['胜 平 负','15 / 3 / 4','17 / 3 / 2']],[5,6,6],9.5)
    para('总体绝对优势从 0.0645 变为 0.0586，约缩小 9.2%。MV 优势从 0.046 降为 0.020，缩小 56.5%；VTAB 从 0.0486 降为 0.0329；EX 从 0.0850 扩大到 0.0960。区间仍不跨零，但它只覆盖固定样本、编码器和 LP 划分下的任务重采样不确定性。')
    para('遗憾增大不等于准确率下降。EX 平均最优准确率从 0.7990 升为 0.8717，SSR 所选准确率从 0.7395 升为 0.7960，遗憾却从 0.0595 升为 0.0757。新旧真值发生变化，不能把差额全部归因于评分核修正。')
    para('原保留表计算一致与原始历史过程完全复现是两种证据。当前支持前者；完整历史缓存缺失仍限制后者。新实验对主方向提供额外支持，并不能证明旧实验每一项上游处理都正确。[S1–S4]')

    page('2 两阶段与混合预算的变化')
    table(['MV 策略','原遗憾','新遗憾','新评估次数'],[
      ['随机选择期望','0.1914','0.1515','1'],['平铺 RankMe','0.144','0.157','119'],['平铺 SSR','0.098','0.137','119'],
      ['RankMe 再 RankMe','0.144','0.137','38'],['SSR 再 RankMe','0.102','0.151','37.2'],
      ['SSR 再 SSR','0.101','0.143','37.2'],['UID 归一化再 RankMe','0.058','0.102','37.4']],[7.4,3.2,3.2,3.2])
    para('次数为不复用代表时的名义候选评估数，未包含参考初始化，也不代表实际耗时。新 SSR 再 RankMe 比平铺 SSR 多 0.014 遗憾，旧差额为 0.004；新值还接近随机选择。相对平铺 RankMe 的差值为 −0.006，五任务区间 [−0.042, 0.021]，尚未确立可靠收益。')
    para('正式版仅将该流程称为五任务概念验证，已承认 UID 流程更好。因此，应说其新协议下的实用支持减弱，不能把正式版改述为曾证明普遍最优或一般性无损。')
    heading('混合预算强收益没有保持')
    table(['标签筛选预算','原文 H-score','新 Fisher 类分数','新正则化 H-score'],[
      ['K 为 5','0.0890','0.1474','0.1513'],['K 为 35','0.0180','0.2300','0.2300']],[4.2,4.2,4.3,4.3],9.5)
    para('历史 H-score 名称对应的现存实现属于类内协方差 Fisher 类分数；新实验将它与总协方差 H-score 分开，均明确加入岭正则。历史入口的正则参数及特征处理并未全部恢复，因此不是仅改名称即可逐值对照。')
    para('本轮独立验证了 900 组架构子集与两方法、五任务形成的 9000 条选择记录。候选、遗憾和有无复用成本均吻合。由此排除了该结果反转是当前汇总选择代码算错造成的解释；具体成因仍需分离实验协议变化。[S2 S4 S6]')

    page('3 参考和参数敏感性')
    table(['VTAB 参考设置','正式发表版','新实验'],[
      ['STL10 单参考','0.0614','0.0807'],['四参考 排除当前目标','0.0550','0.0843'],
      ['五参考 排除当前目标','原保留表为 0.0629','0.0400']],[8,4.5,4.5])
    para('四参考原来的小幅收益未复现；五参考的新均值较好，但属于探索性证据，不据此重选默认参考。五参考旧值来自保留分析表，不是正式论文的核心四参考主张。组合均先排除与当前目标同名的数据集，再对对齐度取中位数。')
    table(['参考样本数','Seed 42','Seed 43','Seed 44'],[
      ['100','0.0814','0.0829','0.0821'],['250','0.0821','0.0829','0.0843'],
      ['500','0.0807','0.0850','0.0807'],['1000','0.0807','0.0843','0.0807']],[5,4,4,4])
    para('三份主样本分别从全部 5000 张 STL10 训练图像中抽取，再取嵌套前缀。1000 张参考的遗憾范围为 0.0807 至 0.0843；全部设置为 0.0807 至 0.0850。这是固定编码器和目标下的观测范围，不能当作跨参考域置信区间。')
    table(['保留维数 k','新 MV 遗憾','新 VTAB 遗憾'],[
      ['5','0.1080','0.0514'],['10','0.1370','0.0593'],['20 默认','0.1370','0.0807'],['50','0.1640','0.1164'],['100','0.1640','0.1329']],[6,5.5,5.5])
    para('正式版明确表示最终协议的 k 敏感性尚未建立。新增结果说明参数会影响表现，而非推翻原文已有的稳健性证明。保留 k 为 20、校正系数为 1 的默认设置是避免用本次测试结果反向选择配置的合理做法。[S3 S4 S7]')

    page('4 对照方法和几何诊断')
    table(['MV 对照','原遗憾','新遗憾'],[
      ['默认 SSR','0.098','0.137'],['Top128 RankMe','0.134','0.132'],['Top256 RankMe','0.134','0.148'],
      ['Top512 RankMe','0.151','0.131'],['Top768 RankMe','0.142','0.155'],
      ['平铺 UID 归一化','0.364','0.091'],['减去对数宽度','0.200','0.209'],
      ['DiSCO G 为 6','0.145','0.171'],['DiSCO G 为 8','0.145','0.151']],[8,4.5,4.5])
    para('谱截断及 UID 的旧辅助比较部分使用 118 个候选，新实验使用完整 119 个候选。原来四个截断均差于 SSR 的排序不再保持，但不宜将跨协议的差异表述为单一修正的因果效应。DiSCO 使用标签，应与零标签方法分开。')
    para('全 22 单元中 Top128 遗憾为 0.0866，低于 SSR 的 0.0912；差值 −0.0047 的探索性目标聚类区间为 [−0.0412, 0.0397]，跨零。这不确立截断方法已显著优于 SSR。')
    table(['诊断','原 RankMe 或原值','新 RankMe 或新值'],[
      ['MV 分数宽度相关 RankMe / SSR','0.609 / 0.305','0.741 / 0.335'],
      ['MV 分数LP相关 RankMe / SSR','0.352 / 0.512','0.012 / 0.144'],
      ['族内相关 RankMe / SSR','0.527 / 0.519','0.008 / −0.148'],
      ['可计算的族内组数','173','128'],
      ['对齐度与残差类间方差相关','−0.9595','−0.9536'],
      ['残差方差与LP平均相关','0.4203','0.4092']],[8,4.5,4.5],9.5)
    para('宽度关联减弱与参考补空间几何诊断基本保留；与 LP 的预测关联变弱，族内结果未保持，且有效组集合不同。EX 有标签对照、SSL、LogME、NCTI 和 LEEP 代理等未全部重建；移出新稿并不等于已证明历史值错误。[S1 S4]')

    page('5 哪些修改必须保留')
    heading('有效秩的尺度依赖属于明确实现错误')
    para('论文有效秩只依赖奇异值的相对比例。旧矩阵接口先计算 Gram 矩阵，再以固定绝对阈值删除特征值，非零整体缩放可能改变结果。新实现先将矩阵提升为 float64 并作整体幅度归一化，再直接 SVD；该操作保留谱比例与右奇异子空间。')
    table(['对角特征整体缩放','旧有效秩','新有效秩'],[
      ['1','2.600490','2.600490'],['0.00001','1.889882','2.600490'],['0.000001','1.000000','2.600490']],[7,5,5])
    para('纠正尺度依赖是必要的；直接 SVD 是一种合理实现，并不是唯一可行实现。保留全部正奇异值符合声明的数学定义，数值噪声仍应通过间隙和误差诊断控制。不能由这一反例推断所有历史主结果都被该接口污染，因为部分历史入口使用直接 SVD。')
    heading('子空间边界需要明确处理')
    para('在截断边界有并列奇异值的反例中，旧 SA 在同一正交基变换前后从 0.500000 变为 0.990931。新实现拒绝该非唯一边界，符合其支持范围。落实边界约定是必要的；选择拒绝评分属于保守政策，也可以另行定义完整并列块方法，但后者会改变协议。已接受的新主实验没有触发此边界。')
    heading('基线命名和依赖必须准确')
    para('现存 baselines.py 与 run_final_benchmark.py 的所谓 H-score 均以类内协方差为分母，是正则化 Fisher 类分数。标准 H-score 使用总协方差。修正名称或实现是必要的；新增岭参数的取值属于明确的实现选择，不应称为唯一标准定义。[S9]')
    para('默认 DiSCO 路径需要 scikit-learn，发布依赖应声明。VTAB 宽度图实际为七个非参考任务，原文八数据集的描述应更正。这两项分别影响复现环境和文字准确性，不自行否定主表。')

    page('6 哪些修改属于实验设计')
    table(['修改','必要性判断','对新旧可比性的影响'],[
      ['每个编码器使用一次官方变换','建立清晰预处理基准合理','更改历史双变换特征及相关 oracle'],
      ['统一 StandardScaler 与 LP','建立共同可追溯真值合理','重新训练会改变准确率与候选排序'],
      ['固定当前库解析的权重标签','新实验可复现性所需','相同名称不证明与历史权重相同'],
      ['明确目标和参考同一编码器','方法定义要求','状态哈希与变换匹配提供证据'],
      ['哈希 清单 完整支持保护','接受实验结果所需','减少静默混用和缺失候选偏差'],
      ['国内镜像与下载超时调整','工程上的可选措施','在固定官方文件哈希下不应改变科学对象'],
      ['k 参考组合及抽样扫描','新增辅助研究','不得据测试均值直接更换主默认值'],
      ['删除未复现的泛化表述','新稿与证据一致所需','不授权覆盖已发表历史记录']],[4.8,5.5,6.7],9.5)
    para('统一预处理是统一执行原则，而非所有架构使用同一个图像变换。不同官方权重仍可能采用不同尺寸、插值、裁剪和归一化，因此新实验没有单独识别预处理的因果影响。')
    para('新 MV / VTAB / EX 分别有 87 / 24 / 50 个不同的权重状态与变换组合。35 个名义 MV 组中，28 个有至少两个不同组合。别名去重不改变当前主比较的逐任务遗憾，但改变随机选择权重与成本含义。不能据此反推历史实际编码器组合数。')
    para('当前零标签分数使用整个目标样本的图像特征，包括后续 LP 测试部分；LP 的标准化和分类器只在训练部分拟合。该协议允许无标签目标分布信息，不能自动解释为仅使用训练图像的严格归纳式选择实验。有标签辅助评分使用全部评分样本标签，已单列为特权诊断。')

    page('7 第二轮独立核查的结果')
    para('本轮未复用结果汇总作为正确性判断的唯一依据。服务器直接读取原始数据集标签、保存样本索引和特征，并用独立数值路径重新计算。除新增审计输出外，不覆盖任何实验结果。')
    table(['核查内容','覆盖范围','结果'],[
      ['原始数据标签与样本索引','11 数据集 1177 个单元','一致'],['参考标签与变换记录','170 个模型阶段','一致'],
      ['LP 训练测试划分','1177 个单元','完整无重叠且符合 seed 0'],
      ['EX 对齐度独立复算','510 个单元','最大误差 '+f"{audit['ex_alignment_max_error']:.2e}"],
      ['独立 SVD 协方差 UID 及 LP','8 个真实特征单元','全部通过'],
      ['主选择与目标聚类统计','22 单元 100000 次重采样','与主表一致'],
      ['混合预算选择和成本','9000 条记录','逐条一致'],
      ['既有结果级检查重跑','2594 项','通过'],['Journal 自动测试','21 项','通过']],[7.5,6.3,3.2],9.5)
    para('八个数值单元使用 SciPy gesvd，将原始缓存提升为 float64 后直接分解，不调用新评分核，也不使用其全局缩放。对齐度由交叉矩阵的奇异值独立求得；协方差分数使用直接稠密矩阵分解，与低秩 Woodbury 实现对照；UID 使用全距离矩阵核对；LP 从保存 float32 特征重新拟合。')
    maxrank=max(x['rank_relative_error'] for x in audit['checks']);maxsa=max(x['alignment_absolute_error'] for x in audit['checks']);maxcov=max(max(x['fisher_relative_error'],x['hscore_relative_error']) for x in audit['checks'])
    para(f'最大有效秩相对误差 {maxrank:.2e}，最大 SA 绝对误差 {maxsa:.2e}，协方差分数归一化误差最大 {maxcov:.2e}。八个 LP 重训后的测试预测与原保存预测逐项相同，没有新增收敛警告。')
    para('本地与服务器的评分、重建、辅助计算和辅助汇总代码 SHA256 一致。独立参考抽样已有 2016 项对齐度复核，本轮再次验证下载清单的 102 个不可变文件哈希。原 camera-ready 六个冻结文件保持不变。[S5–S8]')

    page('8 真实特征对照和核查边界')
    table(['编码器和任务','维度','原尺度旧核','新核','缩小后旧核'],[
      [x['candidate'].replace('.torchvision_tv_v1',' TV1').replace('.a1h_in1k',' a1h')+'\n'+x['task'],str(x['shape'][1]),f(x['old_public_matrix_rank'],3),f(x['new_rank'],3),f(x['old_rank_at_scale_1e_minus6'],3)] for x in audit['checks']],[7.2,1.8,2.7,2.7,2.6],9)
    para('缩小指整矩阵乘以 0.000001。此表比较同一份新缓存上的旧公开矩阵接口与新核，并非恢复原历史特征。对照器已在两类 Gram 形状与两种尺度上核对旧接口的精度和求和顺序。')
    para('在原始尺度下，旧新有效秩通常非常接近；缩小后，旧接口在大多数所测单元退化为 1。由此可以确认尺度修复确有必要，但没有证据把主表的较大变化主要归因于该数值修复。选取的八个单元用于覆盖架构、维度和任务差异，不是随机抽样，也不能据其误差界推断全部特征。')
    heading('没有被本次核查证明的事项')
    para('第一，八个 LP 重训通过不等于全部 1177 个 LP 都重新独立训练过。本轮对全部单元验证了标签、划分和既有产物；更强的全量独立训练仍是另一项工作。')
    para('第二，EX 全量目标特征已按存储协议释放。其 510 个对齐度由保存的目标子空间和重新分解的实际参考特征核对，不能证明已从 EX 原图再次重提全部特征。')
    para('第三，本轮没有重新下载并加载全部权重，也没有重新执行全部 GPU 提取。权重来源与预处理的检查结合已有清单和代码；哈希证明身份一致，不代替对上游定义的科学判断。')
    para('第四，旧缓存及部分运行来源缺失，阻止严格历史端到端复现。新协议的正确性不能据此推出所有旧值错误，也不能证明所有差异只来自预处理。[S6 S8]')

    page('9 对已发表结论的处理建议')
    para('主要理论结论仍限于给定模型下的有效秩缩放和有条件的联合基变换不变性。新增实验没有推翻这些结论，也没有使它们变为任意下游任务的准确率保证。')
    para('主要经验比较保留：SSR 在三个重建池上平均优于 RankMe。实用贡献的支持范围收窄：两阶段不再呈现原来的质量保持程度，混合预算强收益没有复现，参考与对照排序依赖协议。不得仅用主比较仍显著来概括所有发表内容都不受影响。')
    para('正式版已经披露预处理异质、参考启发式、五任务两阶段范围和 UID 流程更好。新结果应与这些原有边界一起解读，不应把原文改述为曾提出普遍最优或无条件稳健的主张。')
    table(['处理优先级','具体事项','理由'],[
      ['优先核对更正范围','H-score 身份与图中七八任务描述','已定位的实现或文字不一致'],
      ['同步完善发布说明','有效秩尺度阈值 边界约定 依赖','影响读者重用与复现实验'],
      ['另列重建结果说明','主表变动 两阶段和混合预算反转','变化含协议因素 不直接覆盖历史数值'],
      ['后续分离实验','固定权重样本后逐项改变预处理和 LP','识别差异来源 避免单因果归因']],[3.3,7.5,6.2],9.5)
    para('建议作者组形成局部错误清单与新协议结果说明，再向原出版方咨询更正或补充说明方式。当前证据不足以判定整篇主要发现失效，但也不能保证无需更正。正式记录的处理应由编辑和出版方依其政策决定。[S10]')
    para('本次没有发现要求重跑全部新主实验的已确认计算错误，因此保留当前冻结默认设置与结果。后续应优先增加独立任务验证、严格区分有无标签预算、评估真实部署成本，并在可控的小规模模型集合上开展预处理与 LP 的分离对照。')

    page('10 全部任务单元的数值对照')
    para('此表逐行匹配相同候选名称支持与目标名称。新旧预处理、实际编码器解析和 LP 可能不同；表中差值仅描述两次实验，不能单独解释为修复效应。',small=True)
    names={'cifar10':'CIFAR10','cifar100':'CIFAR100','dtd':'DTD','eurosat':'EuroSAT','fashion_mnist':'Fashion','fgvc_aircraft':'Aircraft','flowers102':'Flowers','food101':'Food101','pets':'Pets','svhn':'SVHN'}
    rows=[]
    for pool in ['MV','VTAB','EX']:
        for x in mainrows:
            if x['pool']==pool:rows.append([pool,names[x['task']],f(x['rankme_regret_published']),f(x['ssr_regret_published']),f(x['rankme_regret_rebuild']),f(x['ssr_regret_rebuild'])])
    table(['池','任务','原 RM','原 SSR','新 RM','新 SSR'],rows,[1.5,4.3,2.8,2.8,2.8,2.8],9)
    para('变化较大的 SSR 单元包括 MV 的 DTD 与 CIFAR100、VTAB 的 SVHN、EX 的 Aircraft；同时 EX 的 CIFAR100 与 Pets 等有所改善。新结果并非所有任务一致变好或一致变差。完整 CSV 同时保留 oracle、所选准确率及随机基准。[S3]')

    page('11 证据定位和复核方式')
    source_start=len(report.paragraphs)
    para('下列路径均相对于项目根目录。报告中的判断区分数值复核、代码审查及科学解释；通过检查不是对未检查环节的保证。',small=True)
    sources=[
      ('S1 正式发表版','paper/Paper06_camera_ready_en.pdf；摘要第1页，预处理第3页，两阶段第9至10页，附录第15与18页。'),
      ('S2 原保留结果','results/p0_vgg_pair_20261104/p0_aggregate_v2/；results/camera_ready_p0_20261104/；Journal/results/baseline_audit_20261121/。'),
      ('S3 主结果对照','Journal/results/published_comparison_20261122/all_22_units.csv 与 pool_summary.csv；原始新主表位于 Journal/results/rebuild_20261121_local/。'),
      ('S4 辅助实验','Journal/results/auxiliary_20261121/；two_stage_summary.csv、mixed_budget_summary.csv、reference_rows_summary.csv、control_summary.csv、summary.json。'),
      ('S5 完整性核查','Journal/results/auxiliary_20261121/result_audit.json；Journal/results/rebuild_20261121_local/integrity_audit.json。'),
      ('S6 本轮汇总独立核查','Journal/results/published_comparison_20261122/independent_derived_audit.json；tests_20261122.log。'),
      ('S7 独立参考抽样','Journal/results/independent_reference_20261121/audit.json、summary.csv、download_manifest.json。'),
      ('S8 本轮服务器独立核查','Journal/results/second_review_20261122/review_summary.json、raw_data_audit.json、ex_alignment_checks.json、numeric_sample_checks.json。'),
      ('S9 H-score 原作者定义','https://github.com/YaojieBao/An-Information-theoretic-Metric-of-Transferability  中 getHscore；总协方差逆乘类均值协方差。'),
      ('S10 发表记录处理原则','COPE Retraction Guidelines，August 2025，https://doi.org/10.24318/cope.2019.1.4；局部更正范围需由出版方评估。'),
      ('S11 关键实现定位','旧：code/metrics/reff.py 第19行、code/metrics/subspace_alignment.py、code/baselines.py 第123行、code/run_final_benchmark.py 第246行。新：Journal/code/scoring.py、rebuild_benchmark.py、auxiliary_rebuild.py 第50行。')]
    for title,text in sources:
        p=report.add_paragraph()
        r=p.add_run(title+'  ');r.bold=True;r.font.size=Pt(9)
        p.add_run(text).font.size=Pt(9)
    para('独立核查入口',bold=True)
    para('本地：python3 Journal/code/review_derived_tables_20261122.py\n服务器：python code/second_review_20261122.py --journal <服务器 Journal 目录>\n构建本报告：使用包含 python-docx 的文档运行时执行 Journal/code/build_comparison_review_doc.py。',small=True)
    para('数据版本与作者组处理建议',bold=True)
    para('审计记录保存代码 SHA256、抽查候选和误差。代码核查与文档生成均不修改原 camera-ready，也不对外发送更正请求。独立审计使用原实验环境读取数据，并以不同数值路径复算，不等同于独立研究团队的外部复现。',small=True)
    for p in report.paragraphs[source_start:]:
        p.paragraph_format.space_after=Pt(3)
        p.paragraph_format.line_spacing=1.05
    OUT.parent.mkdir(exist_ok=True);report.core_properties.title='新旧实验数据对比与代码核查报告';report.core_properties.subject='SSR RankMe 实验重建与实现必要性核查';report.core_properties.author='';report.save(OUT)
    manifest=dict(output=str(OUT),sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),source_audit_sha256=hashlib.sha256((R/'review_summary.json').read_bytes()).hexdigest(),builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (C/'document_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(OUT)

if __name__=='__main__':main()
