# Journal 工作边界

用户于 2026-11-21 明确要求：不要修改之前的 camera-ready 论文；在 Journal 内保存论文副本并只修改副本。

- 仓库根目录 `paper/` 中的会议版 LaTeX、PDF、图表及 checklist 作为只读基线，不覆盖、不重新生成到原目录。
- 当前可编辑论文副本位于 `Journal/paper/conference_corrected/`；构建入口为 `Journal/code/build_corrected_pdfs.py`。
- 后续期刊研究的代码、实验、结果和写作保存在 `Journal/`。会议版数值作为冻结基线读取。
- 不把 VGG 局部验证写成全池验证；完整重建完成前，不宣称新协议下核心实验结论已经得到确认。
- 此处不保存服务器密码、令牌或私钥。
