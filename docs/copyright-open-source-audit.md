# pypBasex 开源版权审计

审计日期：2026 年 7 月 30 日

## 范围

本次审计覆盖：

* 当前 Git 跟踪文件和 `git status` 可见的尚未提交项目文件；
* `git rev-list --all` 可达历史中的全部路径和 133 个不同 Python blob；
* 根目录元数据、README、测试、设计记录、LaTeX 稿件和 BibTeX 数据；
* 直接、可选、开发和构建依赖；
* PyPI 上现有的 `pbasex 1.3.0` 及其上游 CPBASEX 仓库；
* 提交记录中的人类作者和 AI 生成来源线索。

本次判断针对仓库中可见材料。未进入仓库的本地论文、Zotero 附件、原始
pBasex C 源码、雇佣协议和机构知识产权政策不在可直接核验的材料中。
`.venv`、`paper/build` 等被 Git 忽略的环境和生成产物不属于发布审计范围。

## 结论

当前仓库具备开源条件，但发布前存在一个确定的阻断项和两个需要权利人确认的
条件。

1. 确定的阻断项：仓库没有 `LICENSE`，`pyproject.toml` 也没有许可证表达式和
   许可证文件声明。公开 GitHub 仓库不会因此自动成为开源项目。GitHub 官方文档
   明确说明，无许可证时默认版权法适用，其他人没有复制、分发或创作衍生作品的
   一般许可。[GitHub Licensing a repository](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
2. 权利归属条件：Git 历史只显示一名人类提交作者
   `xiaoyuleiba <153716309+xiaoyuleiba@users.noreply.github.com>`，但仍需由发布者
   确认代码是否属于雇主、学校、资助项目或其他合同主体。版权可以因职务作品或
   合同转让而归属于创作者之外的主体。
   [U.S. Copyright Office, What is Copyright?](https://copyright.gov/what-is-copyright/)
3. 来源条件：仓库证据支持独立实现，没有发现对 CPBASEX 代码的可识别字面复制。
   如果实际开发曾直接翻译未公开的原始 C 程序，或使用了未记录的第三方代码，
   则还需按该来源的许可证或授权处理。

在满足上述条件后，单就当前可见版权材料，开源风险为低到中等。无需因为实现
García、Nahon 和 Powis 论文描述的 pBasex 方法本身而取得论文作者的版权许可。
版权保护程序代码和论文的具体表达，不保护算法、程序思想、操作方法或数学概念。
[WIPO, What Can I Protect with a Copyright?](https://www.wipo.int/en/web/copyright/protection)

## 仓库证据

### 许可证缺失

* 根目录没有 `LICENSE`、`COPYING` 或同类文件。
* `pyproject.toml` 的 `[project]` 只有名称、版本、描述、README、作者、Python
  版本和依赖，没有 `license` 或 `license-files`。
* README 没有授予使用、修改或再分发权利的条款。

因此，目前可以把仓库设为公开可读，但不能准确称为开源软件。

### 提交者和 AI 来源

* 全部 60 个可达提交的 Git author 均为 `xiaoyuleiba`。
* 其中 29 个提交含
  `Co-Authored-By: Claude <noreply@anthropic.com>` trailer。GitHub 将该 trailer
  用于提交作者归属显示，但该元数据本身不决定法律上的版权共有关系。
  [GitHub, Creating a commit with multiple authors](https://docs.github.com/en/pull-requests/how-tos/commits/creating-a-commit-with-multiple-authors)
* Anthropic 当前商业条款规定，客户保留输入权利、拥有输出，Anthropic 将其对
  输出可能拥有的权利转让给客户；消费者条款也将 Anthropic 对输出可能拥有的
  权利转让给用户。
  [Anthropic Commercial Terms](https://www.anthropic.com/legal/commercial-terms),
  [Anthropic Consumer Terms](https://www.anthropic.com/legal/consumer-terms)
* 美国版权局 2025 年 AI 报告认为，AI 辅助创作不妨碍人类创作部分受保护；纯
  AI 生成材料或人类控制不足的表达不受美国版权保护，单独提供提示词通常不足以
  构成人类作者身份。
  [U.S. Copyright Office, AI Report Part 2](https://www.copyright.gov/ai/Copyright-and-Artificial-Intelligence-Part-2-Copyrightability-Report.pdf)

这意味着 Claude trailer 不会自动产生 Anthropic 的共有版权主张。它也不能证明
每一行都具有人类作者资格，或保证输出没有第三方相似内容。发布者应保留设计
记录、测试、人工修改和评审记录，用于说明人类对结构、选择、修改和最终表达的
控制。若 AI 服务由雇主或机构账户提供，还需确认服务条款中的 `Customer` 是个人
还是组织。

### 与现有 CPBASEX 的比较

PyPI 已有另一个名为 `pbasex` 的项目，版本 1.3.0 于 2020 年 1 月 8 日发布，
元数据标为 MIT，作者为 Elio Champenois。其上游 CPBASEX 仓库也使用 MIT
许可证。
[PyPI pbasex](https://pypi.org/project/pbasex/),
[CPBASEX repository](https://github.com/e-champenois/CPBASEX)

本次取得 PyPI 官方源码包 `pbasex-1.3.0.tar.gz`，SHA 256 为
`840311e03f7a7aed309fc6f8b05a98af9968058a7a28fbfe8bef0964c7a66786`，与
PyPI 公布值一致。比较方法如下：

1. 对 CPBASEX Python 源码和本仓库 Python 源码去除注释、换行和缩进 token；
2. 比较当前工作树；
3. 比较 Git 全历史中的 133 个不同 Python blob；
4. 记录最长连续相同 token 序列。

最长序列为 7 个通用 token，内容是 `= np . arange ( 0 ,`。CPBASEX 的关键名称
`get_gData`、`findG`、`findGinv`、`rBFs`、`unfoldQuadrant`、`quadrant`、
`h5py` 和 `dill` 均未出现在本仓库的实现、测试或基准代码中。现有结构、API、
持久化方式和数值实现也明显不同。未发现需要保留 CPBASEX MIT 版权通知的实质
代码片段。

该比较能发现字面复制，不能检测非字面翻译。如果开发者实际参考或翻译了
CPBASEX 的具体源码，应保留其完整 MIT 通知：
`Copyright (c) 2017 Elio Gilbert Champenois`，并在第三方声明中标出相应文件。
MIT 条款要求其版权和许可通知随软件的副本或实质部分保留。

### 论文和公式

当前仓库没有提交 García 等人 2004 年论文的 PDF、图、表或实验数据。
`paper/main.tex` 只有简短的原创范围说明，`paper/references.bib` 记录书目信息；
README 和设计文档提供 DOI、方法归属以及重新表述的数学公式。

这类引用和独立实现本身没有显示出版权侵权。WIPO 说明版权不保护思想、过程、
操作方法和数学概念。具体论文文字、图、表和版式仍受保护。AIP Publishing 的
权限页面说明，非作者重新发表摘录、图或表，以及改绘材料，通常需要许可。
[AIP Publishing, Permission to Reuse Content](https://publishing.aip.org/resources/researchers/rights-and-permissions/permissions/)

如果今后把论文原图、原表、大段原文或紧密改写内容加入 README、文档或稿件，
应先核对该文章的具体授权状态并取得所需许可。仅写引用不能替代复制许可。

### 依赖

`pyproject.toml` 当前声明：

* 运行时：NumPy、SciPy；
* 可选运行时：joblib；
* 开发：pytest、Ruff、joblib；
* 构建：uv_build。

仓库没有 vendored 第三方源码或二进制依赖。NumPy 使用 modified BSD，
SciPy 使用 BSD，joblib 使用 BSD，pytest 和 Ruff 使用 MIT，uv 使用
Apache 2.0 或 MIT 双许可证。
[NumPy license](https://numpy.org/doc/stable/license.html),
[SciPy](https://scipy.org/),
[joblib documentation](https://joblib.readthedocs.io/en/stable/),
[pytest license](https://github.com/pytest-dev/pytest/blob/main/LICENSE),
[Ruff license](https://github.com/astral-sh/ruff/blob/main/LICENSE),
[uv license](https://docs.astral.sh/uv/reference/policies/license/)

普通 Python wheel 只声明依赖而不把这些依赖复制进本项目时，它们不会迫使本项目
采用相同许可证。若以后发布独立可执行文件、容器、离线环境或包含依赖二进制的
安装包，应随分发物保留被捆绑组件要求的版权、许可证和第三方通知。

## 发布前处理

推荐把库代码采用 MIT 许可证。它与现有科学 Python 依赖兼容，也与 CPBASEX 的
许可证一致。若更重视禁止使用项目名为衍生产品背书，可采用 BSD 3 Clause。两者
均在 OSI 批准清单中。
[OSI Approved Licenses](https://opensource.org/licenses)

发布前应完成以下事项：

1. 确认实际权利人，核对雇佣、学校、资助、合作和 AI 服务账户条款。许可证中的
   copyright holder 应填写真正有权授权的个人或组织。
2. 在根目录加入标准 `LICENSE` 全文。
3. 在 `pyproject.toml` 加入 SPDX 表达式，例如 `license = "MIT"`，并加入
   `license-files = ["LICENSE"]`。PyPA 当前规范要求 `license` 使用有效 SPDX
   表达式，`license-files` 指定随 sdist 和 wheel 分发的法律文件。
   [PyPA pyproject metadata specification](https://packaging.python.org/specifications/declaring-project-metadata/)
4. 在 README 写明许可证及其适用范围。如果代码、设计文档和未来论文稿使用不同
   许可证，应逐个目录说明，避免根许可证的范围含糊。
5. 保留 García、Nahon 和 Powis 的论文引用。若没有复制 CPBASEX 代码，可以把
   CPBASEX 列为相关实现或学术致谢，无需把其 MIT 通知声明成项目组成部分。
6. 对将要公开的最终提交再次执行来源和历史审计，因为当前工作树还有未提交修改。
7. 构建 sdist 和 wheel，检查两个归档都包含 `LICENSE`，且生成的 Core Metadata
   含正确 `License-Expression` 与 `License-File`。
8. 为未来外部贡献规定 Developer Certificate of Origin、CLA 或明确的
   inbound equals outbound 规则，避免多人贡献后无法统一授权。

达到第 1 至第 4 项并保持当前独立实现边界后，可以把该仓库作为真正的开源库
发布。现有证据没有显示需要取得 2004 年论文作者或 CPBASEX 作者的代码版权许可。
