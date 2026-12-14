# pypBasex 开源版权审计

初次审计日期：2026 年 7 月 30 日
复核与更新日期：2026 年 12 月 14 日（v1.0.0 公开发布前）

## 范围

本次审计覆盖：

* 当前 Git 跟踪文件；
* `git rev-list --all` 可达历史中的全部 103 个提交及其路径、Python blob 和
  新增内容；
* 根目录元数据、README、测试、基准、设计记录、研究笔记、LaTeX 稿件和
  BibTeX 数据；
* 直接、开发和构建依赖；
* PyPI 上现有的 `pbasex 1.3.0` 及其上游 CPBASEX 仓库；
* 提交记录中的人类作者和 AI 生成来源线索。

本次判断针对仓库中可见材料。未进入仓库的本地论文、Zotero 附件、原始
pBasex C 源码、雇佣协议和机构知识产权政策不在可直接核验的材料中。
`.venv`、`dist/`、`paper/build/`、`temp/`（自带 `.gitignore`，含本地实验数据）
和 `.claude/` 等被 Git 忽略的环境、数据和生成产物不属于发布审计范围。

## 结论

仓库满足开源发布条件，采用 MIT 许可证，以 v1.0.0 公开发布。

1. 许可证（已解决）：根目录加入 MIT 标准全文 `LICENSE`，版权人为
   `xiaoyuleiba`。`pyproject.toml` 声明 `license = "MIT"` 和
   `license-files = ["LICENSE"]`。README 写明许可证适用于仓库全部文件，
   并加入免责声明。
2. 权利归属：Git 历史只显示一名人类提交作者
   `xiaoyuleiba <153716309+xiaoyuleiba@users.noreply.github.com>`。发布者已选定
   以该身份作为版权人。如代码受雇主、学校或资助合同约束，应由发布者自行确认
   授权权限。[U.S. Copyright Office, What is Copyright?](https://copyright.gov/what-is-copyright/)
3. 来源：仓库证据支持独立实现，没有发现对 CPBASEX 代码的可识别字面复制。

无需因为实现 García、Nahon 和 Powis 论文描述的 pBasex 方法本身而取得论文
作者的版权许可。版权保护程序代码和论文的具体表达，不保护算法、程序思想、
操作方法或数学概念。
[WIPO, What Can I Protect with a Copyright?](https://www.wipo.int/en/web/copyright/protection)

## 许可证选择

作者不以本项目获取收益，也不对计算结果承担责任，因此采用宽松许可证。

* 选定 MIT：条款最短，含 "AS IS" 无担保声明和作者责任限制条款，与 NumPy、
  SciPy、joblib（BSD）及同领域 PyAbel、CPBASEX（MIT）一致，在 OSI 批准清单中。
  [OSI Approved Licenses](https://opensource.org/licenses)
* 未选 GPL 系列：衍生作品须开源，会给下游科研代码增加义务。
* 未选 WTFPL、无许可证或纯公有领域声明：前两者缺乏免责条款，公有领域放弃
  声明在部分法域效力不确定。
* MIT 允许商业使用。"作者不求收益"不等于"禁止他人商用"；禁止商用的许可证
  （如 CC BY-NC）不是开源许可证。
* 许可证免责条款对故意或重大过失造成的损害通常无效（例如《中华人民共和国
  民法典》第 506 条）。这不影响正常发布科研软件的实际风险。

## 仓库证据

### 许可证与包元数据

* `LICENSE`：MIT 标准全文。
* `pyproject.toml`：`version = "1.0.0"`、`license = "MIT"`、
  `license-files = ["LICENSE"]`、`requires-python = ">=3.10"`、Python 3.10 至
  3.14 分类器和项目 URL。按 PEP 639，不再同时使用 License 分类器。
  [PyPA pyproject metadata specification](https://packaging.python.org/specifications/declaring-project-metadata/)
* `CITATION.cff`：软件引用元数据，含 MIT 许可证和原始 pBasex 论文引用。
  Zenodo 和 GitHub "Cite this repository" 均读取该文件。
* `tests/test_package.py` 检查版本、许可证声明和引用元数据的一致性。

### Python 版本

`pyproject.toml` 与 Ruff `target-version` 均为 Python 3.10。`AGENTS.md` 中
"需要 Python 3.14 或更高"的旧表述已改为"支持 Python 3.10 或更高"。CI
（`.github/workflows/ci.yml`）在 Python 3.10 和 3.14 上运行测试、lint 和格式
检查。

### 仓库结构清理

此前 `.claude/worktrees/codex-transform-project-separation` 以 gitlink
（mode 160000）被提交，但仓库没有 `.gitmodules`。公开克隆会得到无法初始化
的空子模块，并暴露本地 AI 工具工作树名称。该条目已从索引移除，`/.claude/`
已加入 `.gitignore`；本地工作树本身未删除。

### 敏感信息与数据

* 全部历史新增内容中未发现本机绝对路径、GitHub、OpenAI 或 AWS 风格密钥、
  密码赋值或私钥。
* 历史中没有大于 500 KB 的 blob，也没有 notebook、PDF 或实验数据文件。
* 所有提交使用 GitHub noreply 邮箱。

### 提交者和 AI 来源

* 全部 103 个可达提交的 Git author 均为 `xiaoyuleiba`。
* 其中 45 个提交含 `Co-Authored-By` AI 工具 trailer。GitHub 将该 trailer
  用于提交作者归属显示，但该元数据本身不决定法律上的版权共有关系。
  [GitHub, Creating a commit with multiple authors](https://docs.github.com/en/pull-requests/how-tos/commits/creating-a-commit-with-multiple-authors)
* Anthropic 当前商业条款和消费者条款均规定将其对输出可能拥有的权利转让给
  用户。
  [Anthropic Commercial Terms](https://www.anthropic.com/legal/commercial-terms),
  [Anthropic Consumer Terms](https://www.anthropic.com/legal/consumer-terms)
* 美国版权局 2025 年 AI 报告认为，AI 辅助创作不妨碍人类创作部分受保护；纯
  AI 生成材料或人类控制不足的表达不受美国版权保护。
  [U.S. Copyright Office, AI Report Part 2](https://www.copyright.gov/ai/Copyright-and-Artificial-Intelligence-Part-2-Copyrightability-Report.pdf)

AI trailer 不会产生 AI 服务商的共有版权主张。设计记录、测试和评审记录可用于
说明人类对结构、选择、修改和最终表达的控制。

### 与现有 CPBASEX 的比较

PyPI 已有另一个名为 `pbasex` 的项目（1.3.0，2020 年 1 月 8 日，MIT，作者
Elio Champenois），其上游 CPBASEX 仓库也使用 MIT。本项目发布名为
`pypbasex`，发布前在 PyPI 上未被占用，与 `pbasex` 规范化后不冲突。
[PyPI pbasex](https://pypi.org/project/pbasex/),
[CPBASEX repository](https://github.com/e-champenois/CPBASEX)

初次审计取得 PyPI 官方源码包 `pbasex-1.3.0.tar.gz`（SHA 256
`840311e03f7a7aed309fc6f8b05a98af9968058a7a28fbfe8bef0964c7a66786`），对两边
Python 源码去除注释和空白 token 后比较当前工作树和全历史 Python blob。最长
连续相同序列为 7 个通用 token `= np . arange ( 0 ,`。CPBASEX 的关键名称
`get_gData`、`findG`、`findGinv`、`rBFs`、`unfoldQuadrant`、`quadrant`、
`h5py` 和 `dill` 均未出现在本仓库中。结构、API、持久化方式和数值实现明显
不同。未发现需要保留 CPBASEX MIT 版权通知的实质代码片段。

该比较能发现字面复制，不能检测非字面翻译。若实际参考或翻译了 CPBASEX 的
具体源码，应保留其完整 MIT 通知 `Copyright (c) 2017 Elio Gilbert Champenois`。

### 论文和公式

仓库没有提交 García 等人 2004 年论文的 PDF、图、表或实验数据。
`paper/main.tex` 只有简短的原创范围说明，`paper/references.bib` 与
`CITATION.cff` 记录书目信息；README、设计文档和 `docs/research/` 提供 DOI、
方法归属以及用自己语言重新表述的公式和分析。

如果今后把论文原图、原表、大段原文或紧密改写内容加入仓库，应先核对授权
状态并取得所需许可。
[AIP Publishing, Permission to Reuse Content](https://publishing.aip.org/resources/researchers/rights-and-permissions/permissions/)

### 依赖

* 运行时：NumPy（modified BSD）、SciPy（BSD）、joblib（BSD）；
* 开发：pytest（MIT）、Ruff（MIT）；
* 构建：uv_build（Apache 2.0 或 MIT）。

仓库没有 vendored 第三方源码或二进制。wheel 只声明依赖，不会迫使本项目采用
相同许可证。若以后发布捆绑依赖的可执行文件、容器或离线安装包，应随分发物
保留被捆绑组件的版权和许可证通知。
[NumPy license](https://numpy.org/doc/stable/license.html),
[SciPy](https://scipy.org/),
[joblib documentation](https://joblib.readthedocs.io/en/stable/),
[pytest license](https://github.com/pytest-dev/pytest/blob/main/LICENSE),
[Ruff license](https://github.com/astral-sh/ruff/blob/main/LICENSE),
[uv license](https://docs.astral.sh/uv/reference/policies/license/)

## 发布流程

| 步骤 | 状态 |
|---|---|
| 加入 `LICENSE`、SPDX 许可证元数据和 `CITATION.cff` | 完成 |
| README 加入安装、引用、许可证、免责声明和 PyPI、Zenodo 徽章 | 完成 |
| 移除失效 gitlink，统一 Python 3.10+ 表述 | 完成 |
| 构建 sdist 和 wheel，核对 `LICENSE` 与 `License-Expression` | 完成 |
| 仓库转为 public，接入 Zenodo GitHub 集成 | 完成 |
| 以 GitHub Release `v1.0.0` 发布；Zenodo 自动归档并分配 DOI | 完成（Concept DOI `10.5281/zenodo.25195082`，v1.0.0 DOI `10.5281/zenodo.25195083`） |
| GitHub Actions 通过 PyPI Trusted Publishing 上传 `pypbasex` | 完成（`pypbasex 1.0.0`） |

## 后续维护

* 外部贡献按 inbound equals outbound 规则处理：贡献者提交 pull request 即表示
  其贡献以 MIT 许可证授权。如贡献者增多，可改为要求 Developer Certificate of
  Origin 签名。
* 每次发布前同步更新 `pyproject.toml`、`src/pypbasex/__init__.py` 和
  `CITATION.cff` 中的版本号；发布工作流会检查 tag 与包版本一致。
