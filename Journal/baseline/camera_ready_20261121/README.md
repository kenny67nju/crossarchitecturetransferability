# 本轮核查的冻结发表基线

此目录保存用户确认的正式发表版本，即本地 camera-ready 的六个文件。2026-11-22 仅复制文件，不改动内容；SHA-256 与 `Journal/results/original_camera_ready_integrity_20261121.json` 中的 2026-11-21 冻结记录完全一致。映射见 `manifest.json`。

根目录 `paper/` 的既有本地改动未混入 Journal 的 Git 提交，所以其远端版本与本目录可能不同。新旧实验对比报告及原稿完整性审计使用本目录对应的版本，而非根据远端根目录版本重新推定正式发表内容。

如需重跑会检查根目录 `paper/` 哈希的审计入口，请在临时检出副本内将这六个文件复制到其对应的 `paper/` 路径。其余论文依赖沿用仓库已发布文件。不要覆盖日常工作的原稿；本目录也不用于修改论文。Journal 新稿入口位于 `Journal/paper/conference_corrected/`。
