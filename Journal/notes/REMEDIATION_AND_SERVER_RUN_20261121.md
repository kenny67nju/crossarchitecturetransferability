# 评分修订与服务器实验记录

## 已完成的四项处理

1. `code/scoring.py` 是 Journal 的统一评分入口：float64、整矩阵等比缩放后直接 SVD、归一化所有正奇异值，不使用原接口的绝对特征值阈值。零矩阵、非有限值和空输入明确报错。
2. `paper/conference_corrected/` 保存中英文订正副本：宽度图改为七个非参考任务；并明确历史实现未专门处理截断边界并列。原会议目录保留为基线。
3. `requirements.txt` 明确包含 scikit-learn；`requirements-server.lock.txt` 记录已验证的服务器版本。新增默认 PCA-128 测试。
4. SA 明确检查截断边界：相对谱间隙不超过 `8*eps(float64)*max(shape)` 或保留方向处于数值零空间时拒绝评分（完整环境空间例外）；间隙低于 1e-6 时另作敏感标记。保持 k=20，不通过改变 k 或删除候选来规避并列。该阈值用于数值诊断，不是下游准确率保证。

本地和服务器均通过 10 项 Journal 回归测试，原会议 8 项测试也通过。英文订正 PDF 为正文 10 页/总 26 页，中文为正文 9 页/总 20 页。已查看英文第 4、7、15、18 页和中文第 4、6、14 页的渲染图，订正内容无溢出、重叠或缺字。

随后新增完整支持集汇总保护测试，本地最终合计 11 项 Journal 测试通过。完整重建的代码快照与哈希存放在 `results/rebuild_20261121_local/`；该快照对应权重下载路径修订后的版本，首个 VGG 重建任务在下载路径修订前完成，特征提取、评分和 LP 计算部分相同。

## 完成的真实缓存对照

服务器工作目录：`/opt/experiments/paper06_cr_repair_20261104/Journal/`。

解释器：`/opt/experiments/paper18_rebuttal_20261024/venv/bin/python`；Python 3.11.11、NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.6.1、pandas 2.2.3。对照评分限制 4 个 CPU/BLAS 线程。

有效运行：`results/vgg_scoring_20261121_v2/`。首轮出现 NumPy 布尔值的 JSON 序列化错误，未形成有效汇总；修复后新建 v2 目录完整重跑，首轮不作为实验结论。

- VGG16/VGG16-BN 的 10 个目标单元以及对应 STL-10 缓存均通过历史 SHA-256 校验。
- 新计算与记录的有效秩最大绝对差 0.000377389，最大相对差 5.843e-7；SA 最大绝对差 2.723e-8。
- 整体缩放 1e-6 和 1e6 后，新有效秩最大相对变化约 2.0e-15；旧矩阵接口在 1e-6 时全部返回 1。
- 最小相对边界谱间隙为 0.001881786，未触发并列或近并列标记。
- 一个真实目标的默认 PCA-128/G8 DiSCO 得分 0.5061531604403982，与历史值完全相同。
- 将 10 行新分数替换进冻结的 132 候选表后，119 候选支持上的 70 个方法—任务选择记录均不变，regret 和候选评估次数不变。辅助分数列仍冻结。
- 22 单元部分替换敏感性结果仍为 RankMe 0.133409、SSR‡ 0.068864；差 −0.064545；聚类 CI [−0.121905, −0.019750]；p=0.00194。MV 分数—宽度相关也不变。

**范围限制：这两个编码器中只有 VGG16 属于多变体主支持，因此真正影响主比较的是 595 个 MV 单元中的 5 行。不能据此宣称全部模型已经验证。**

## 按用户指示开展的完整重建

用户确认其余旧缓存找不到，要求在当前服务器重新计算。新实验命名为 `journal-clean-rebuild-v1`，独立于旧缓存的纯评分修订对照。

- 固定候选清单：MV 119×5、VTAB 24×7、EX 51×10，共 1273 个池—模型—目标单元；合并相同名称后 121 个候选模型。
- 队列共 170 个模型阶段：119 个 MV/VTAB 小样本模型阶段，随后 51 个 EX 完整划分阶段。参考均采用 STL-10 train 的固定 1000 样本。
- MV/VTAB 每任务 1000 个样本，seed=42；EX 使用完整的指定训练划分。所有候选使用相同任务抽样序列。
- 每个模型使用官方配置的图像预处理一次，显式记录权重 tag、源 URL、encoder state hash、特征维度及实际变换；保留 VGG 4096 维隐藏层。
- 重算 LP：80/20 分层划分 seed=0，训练集拟合 StandardScaler，L2 logistic regression C=1、lbfgs、max_iter=1000；记录迭代次数、警告、测试标签及预测。
- 保存每单元的特征哈希、样本 ID、标签哈希、谱、子空间间隙和 LP 结果。小样本特征另存 npz；EX 完整特征在单元计算后释放，避免磁盘容量不足。
- 单 GPU worker，4 CPU 线程、batch=32、2 个数据加载进程；至少保留 8 GiB 空闲磁盘。新下载权重使用工作区临时缓存，模型阶段结束后释放，不清理既有共享文件。
- 所有 11 个数据集已通过构造、首尾样本读取及可用图片清单检查。数据来自现有 `/opt/experiments/paper18_rebuttal_20261024/data` 与 `/opt/paper35/rebuilds/public_full_clean_20261023/raw`，只读复用。
- 初始队列无法直连 Hugging Face；当时优先使用 timm 配置原有官方 URL，仅 HF 托管的公共权重使用 `hf-mirror.com`。2026-11-21 11:13 起，后续 timm worker 切换为固定官方版本、校验完整 SHA-256 的镜像通道，见 `DOMESTIC_MIRROR_20261121.md`。镜像请求不携带账户令牌，下载方式另存 `download_transport.json`。加载后的实际模型 state hash 是来源记录的一部分。
- 某一模型失败会留下失败记录并继续其他模型；`summarize_rebuild.py` 只对完整候选支持的池汇总，不会在缺失模型时发布 22 单元结论。

当前队列已启动：VGG16 的五个 MV 目标单元已经从原图重建完成；随后进入 ConvNeXt 官方权重下载。有效运行队列 PID 为 1367637；独立覆盖率进程会每分钟更新一次 `coverage_summary.json`，在该队列结束后退出并完成最后一次汇总，不发送外部消息。当前状态副本保存在 `results/rebuild_20261121_local/`，实时状态应以服务器文件为准。

新重建改变了历史异质预处理，也重算了 LP，因此新旧 benchmark 的差异不能单独归因于评分核。未经完整重建与汇总，不能认定期刊新协议的主结论保持不变。

## 完整重算确认与收尾检查（2026-11-21 02:08，Asia/Shanghai）

用户再次要求“完整重算一遍”。继续已启动的同一份完整重建，不丢弃已经从原图重算成功的单元，也不将旧表数值用于补齐新实验。

- 02:07:54 服务器快照：已完成 19/170 个模型阶段，第 20 阶段运行中；MV 95/595、VTAB 49/168、EX 0/510。EX 按原计划在小样本阶段后执行。此时没有未解决的模型失败，剩余磁盘约 30.65 GiB。
- 提取、评分、汇总三个核心脚本的服务器 SHA-256 与冻结代码快照一致，未改变当前实验协议。
- 新增 `code/finish_rebuild.py`，后台 PID 1372800。等待队列 PID 1367637 和覆盖率进程 PID 1367786 结束；随后至多追加两轮失败项重试。已成功的模型阶段会跳过。收尾进程使用文件锁并检查既有队列，避免它重复启动同一队列。
- 新增 `code/audit_rebuild.py`。完整覆盖后核查模型/协议来源、参考缓存、样本与标签哈希、保存的谱与评分、小样本特征哈希、LP 划分及保存预测对应的准确率。缺文件、校验错误或 LP 警告会使最终状态成为 `needs_attention`，不会标记为通过。
- 本地与服务器均已通过共 15 项 Journal 测试；另对 VGG16 五个真实重建单元调用新核查程序，全部通过。服务器测试分两批执行（14 项及新增汇总保护 1 项），日志保存于 `results/rebuild_20261121_local/rebuild_completion_tests_20261121.log`。
- 收尾状态：服务器 `results/rebuild_20261121/completion_status.json`；收尾日志：同目录 `finish.log`；最终产物核查：同目录 `integrity_audit.json`。当前状态仍为等待首轮队列结束，尚无全量实验结论。
- 新增脚本与测试的代码快照同时保存在服务器运行目录和本地 `results/rebuild_20261121_local/finalization_source_snapshot/`。
- 再次核对原 camera-ready 六个文件的 SHA-256，均未改变。所有新文件仍仅位于 Journal。

## 文件与运行命令

- 原始重建配置：`configs/rebuild_20261121.json`。
- 服务器预检后固定配置：`configs/rebuild_20261121_resolved.json`。
- 服务器状态：`results/rebuild_20261121/status.json`；总日志：`results/rebuild_20261121.log`；逐模型日志：`results/rebuild_20261121/{small,ex}/{candidate}/worker.log`。
- 从服务器 Journal 目录恢复队列（先确认没有同一队列进程在运行）：

```sh
/opt/experiments/paper18_rebuttal_20261024/venv/bin/python code/rebuild_benchmark.py \
  --plan results/rebuild_20261121/resolved_plan.json --output results/rebuild_20261121
```

- 查看完整支持覆盖率与可用汇总：

```sh
/opt/experiments/paper18_rebuttal_20261024/venv/bin/python code/summarize_rebuild.py \
  --plan results/rebuild_20261121/resolved_plan.json --run results/rebuild_20261121
```

SSH 登录凭据未写入任何项目文件。Journal 仍是本地工作区，受原发布白名单忽略，尚未加入 Git。
