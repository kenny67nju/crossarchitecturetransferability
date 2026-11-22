# 国内镜像下载通道

用户要求寻找国内替代源。2026-11-21 11:13（北京时间）起，后续 timm worker 改用 HF-Mirror 下载对应官方仓库的固定版本权重。当前覆盖 91 个候选名称、62 个不同的 timm 官方仓库；torchvision 的既有下载路径保持不变。

## 版本及一致性

- 官方版本号、文件大小和完整 SHA-256 均直接取自 `huggingface.co` 官方 API，冻结于 `configs/mirror_weights_20261121.json`。下载地址使用完整 commit，避免随 `main` 分支变化。
- `hf-mirror.com` 只作为公开文件传输通道；请求不携带账户令牌。每个文件必须通过官方大小与 SHA-256 校验，截断或内容不符不会作为有效权重使用。
- 对已有编码器，进一步要求参数哈希和预处理字符串与历史成功记录完全相同；记录于 `configs/mirror_encoder_expectations_20261121.json`。检查失败的模型不能进入特征计算。
- 原始候选名、架构/权重 tag、配置、抽样、评分、LP 划分与优化设置没有改变。下载记录独立写入各模型的 `download_transport.json`，不修改冻结实验计划。
- 权重仍使用每个 worker 的临时缓存，结束后释放。大文件传输时限按文件大小调整，避免固定五分钟限制误伤 VGG/ViT。

## 已完成的实测

| 模型 | 权重大小（十进制 MB） | 下载时间 | 核查 |
| --- | ---: | ---: | --- |
| EfficientNet-B0 | 21.4 | 18 秒 | 官方文件哈希通过；此前没有成功编码器可比较 |
| EfficientNet-B2 | 36.8 | 31 秒 | 文件哈希、编码器参数及预处理一致 |
| Mixer-B16 | 239.5 | 273 秒 | 文件哈希、编码器参数及预处理一致 |
| RegNetY-032 | 78.1 | 64 秒 | 文件哈希、编码器参数及预处理一致 |
| Swin-Tiny | 114.3 | 96 秒 | 文件哈希、编码器参数及预处理一致 |
| ViT-B/16 augreg IN21K→IN1K | 346.3 | 338 秒 | 文件哈希、编码器参数及预处理一致；原 NPZ 与镜像 safetensors 加载结果相同 |
| ResNet34（正式队列） | 87.3 | 103 秒 | 文件哈希、编码器参数及预处理一致；10 个 EX 目标全部完成 |

本地和服务器均通过 19 项 Journal 测试，包括截断下载重试、错误内容拒收、可变版本拒收和编码器变化拒收。ResNet34 镜像加载后的首批 7 个 EX 单元通过独立产物核查。

原先使用 NPZ 权重的 ViT 格式兼容性验证也已通过；六项独立验证及正式队列状态汇总保存在服务器 `results/mirror_validation_all_20261121.json`，本地副本位于 `results/rebuild_20261121_local/mirror_validation_all_20261121.json`。全部成功匹配均为完整哈希相同，没有使用数值近似容差来放行不同权重。

## 队列衔接及记录

切换时仅中止了尚未加载模型的 ResNet18 旧 GitHub 下载，父队列继续处理下一个模型；该缺失项仍由原有收尾程序重试。已完成单元没有重跑或覆盖。原 camera-ready 六个文件的哈希再次核实未变。

代码及配置快照位于服务器运行目录和本地 `results/rebuild_20261121_local/mirror_transport_source_snapshot/`。实测、测试、切换及产物核查记录在本地同级目录中；首批验证进程在三项通过后重启，以使后续大文件验证采用按大小计算的传输时限，已通过记录保留。

依据：[HF-Mirror 使用说明](https://hf-mirror.com/)、[Hugging Face 固定版本下载说明](https://huggingface.co/docs/huggingface_hub/main/guides/download)。
