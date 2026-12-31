# 法律问答工程原型

分支：feat/legal-qa-agent-plan。范围：中国大陆日常法律问题；首轮事实追问覆盖劳动、租房、消费和借贷。

已实现来源核验、SQLite不可变快照、中文BM25、完整引用、事实字段检查、受限工具、CLI和本地JSON API。离线运行不需要下载模型。Qwen3、OpenAI兼容接口、BGE与QLoRA的接入代码已提供，模型权重与训练数据尚未准备，尚未实测这些模型。

## 1. 运行

在本目录运行，Python需为3.11或更高版本：

```bash
python -m legalqa.cli --db runtime/corpus.sqlite build --antiword runtime/tools/antiword/usr/bin/antiword
python -m legalqa.cli --db runtime/corpus.sqlite ask '公司口头让我明天不用来了，能拿多少赔偿？'
python -m legalqa.cli --db runtime/corpus.sqlite serve --port 8765
```

本次工作区已生成runtime/corpus.sqlite，可直接执行ask或serve。上面的build用于新环境首次构建；已有数据库时不要重复执行build，更新使用新路径。

本次已在runtime/tools解包antiword 0.37-16，用于2条旧DOC法条的原文核验。未安装到系统。新环境可按下面的命令取得该解析器；如果系统已有antiword，也可给build传入它的绝对路径：

```bash
mkdir -p runtime/tools
cd runtime/tools
apt-get download antiword
dpkg-deb -x antiword_0.37-16_amd64.deb antiword
cd ../..
```

Debian bookworm该包SHA-256为f26b6a843c0d42aa760f45e74e5abd5f9b7cb431803d19c51b6351777c95d12b；发行版和包版本变化时核对实际文件名与包管理器记录。解析器版本和可执行文件哈希记入条文解析凭据。原始DOC仍为权威文件，转换产生的XML仅作解析数据。

纯标准库入口为python -m legalqa.cli build；它核验118条DOCX，隔离2条未启用解析器的DOC和1条缺失HTML。本次启用antiword后核验120条，隔离缺失HTML对应第106条。系统LibreOffice目前因缺少libreglo.so无法启动，--convert-doc选项会如实记录转换失败；使用antiword即可处理这2条DOC。

数据库已存在时build拒绝覆盖。更新应使用新路径，例如runtime/corpus-v2.sqlite，验收后用--db指定新快照重新启动服务；回滚时重新指定旧数据库。单次请求固定一个快照。当前没有后台热切换。

## 2. 问答接口

GET /health返回快照、索引条数、模型配置状态。POST /ask接收以下格式；示例问题为自编演示，不是真实咨询记录：

```json
{
  "question": "房东不退押金怎么办？",
  "topic": "rental",
  "facts": {
    "event_date": "2026-12-01",
    "contract_term": "合同已到期",
    "termination_terms": "退租与押金约定待提供",
    "evidence": "有租赁合同和付款记录"
  }
}
```

topic可省略或使用labor、rental、consumer、loan。snapshot_id可省略；提供时必须与当前服务完全一致。日期字段须为YYYY-MM-DD。facts只接受tools.py中列出的字符串字段；用户事实标为user_provided，不自动证明真实。

CLI的--facts-file读取只包含facts内容的JSON对象。首版不解析上传文件，也不自动把问题中的工资、日期或身份猜成结构化事实；后续需要补材料解析和经确认的事实抽取。

返回status、questions、完整citations、applicability、verification和trace。缺关键事实时最多追问3项。未配置模型时mode=evidence_only且claims为空；有模型时每个claim仍有support_status=unknown与具体核验边界。citation_hard_checks_passed仅表示原文与引用硬检查通过。

POST /calculate-amount接收formula_id、inputs、snapshot_id，目前仅支持labor_article47_hypothetical。inputs必须包含full_years、remaining_months、remaining_days三个整数，monthly_average、local_annual_monthly_average两个十进制字符串，eligibility_assumption=true与pre_2008_service=false。它返回第47条假设前提下的Decimal算术结果，包含工资与年限封顶；补偿资格、工资事实和地区统计口径仍待核定。2008年前工龄返回unknown；不将第47条计算自动解释为违法解除赔偿。

服务默认仅监听127.0.0.1:8765，不持久化问答，不把个人问题加入公共索引。暂未实现多人身份认证或公网发布。请求体上限65536字节；非法参数400，过大413，未知路径404。

## 3. 接入模型

配置文件见[model.example.json](config/model.example.json)，默认generation.provider=none。安装真实模型依赖后，选择以下一种配置：

```bash
python -m pip install -e '.[models]'
```

OpenAI兼容服务的generation字段使用provider=openai、base_url=http://127.0.0.1:8000/v1、model=服务端实际注册名。远程服务另需allow_remote=true，密钥从LEGALQA_API_KEY读取。当前不会自动向远程服务发送问题。使用前核对服务的数据处理设置。

本地Qwen使用provider=local_qwen、path=实际权重目录、revision=已记录版本、device=cpu或cuda。官方chat template设置enable_thinking=false；本地适配器按真实token数限制输入与输出总长16384。OpenAI兼容服务需在服务端固定相同窗口与模型版本。

dense与reranker可分别设为包含path、revision、device的对象，对应BAAI/bge-m3与BAAI/bge-reranker-v2-m3。默认均为null。dense为真实CLS归一化向量，不使用伪向量；BM25与dense通过RRF融合。小库向量在进程内计算，FAISS持久化与缓存尚待实现。reranker在1024 tokens内计算相关性；其索引截断不改变回填原文。BGE截断、召回、CPU速度和显存需实测。

用--model-config指定实际JSON文件后运行ask或serve。模型只能生成规定字段的草稿和选择已有条文ID，不拥有工具执行权。结构不合格最多修复一次，再降级到依据模式。

## 4. 训练与数据

[QLoRA配置](config/qlora.json)已给出r=16、alpha=32、4096 tokens、2 epochs、有效batch16等起始参数；[训练入口](legalqa/training.py)包含真实NF4、double quant、assistant轮次监督与adapter保存代码。尚未安装完整训练依赖或运行GPU单批次。

训练、开发、盲测必须分别为非空JSONL，每条严格包含sample_id、group_id、origin、messages、evidence_ids、snapshot_id、review。messages中的每项只含role与content；原生tool_calls数据格式尚需扩展。review严格包含status、reviewer_id、pii_status、usage_basis、legal_review_status。status与legal_review_status均须approved，pii_status为redacted或no_personal_data，并填写审阅人与使用依据。

```bash
python -m legalqa.cli --db runtime/corpus.sqlite check-data --train data/private/train.jsonl --dev data/private/dev.jsonl --blind data/private/blind.jsonl
python -m pip install -e '.[training]'
python -m legalqa.training --root ../.. --db runtime/corpus.sqlite --train data/private/train.jsonl --dev data/private/dev.jsonl --blind data/private/blind.jsonl --model models/Qwen3-8B --output runtime/qlora-run-01
```

这些路径是待准备资产的约定，并非已经存在的数据或权重。未提供真实训练集。check-data检查字段、审阅状态、依据、快照、跨集合group_id与精确问题去重；元数据检查不能替代专业审阅、许可核实或语义近重复检查。训练器只读取train与dev用于优化，盲测仅用于分组防泄漏检查。标签屏蔽system/user/tool轮次，监督assistant轮次含模板边界；不截断超长样本。需用选定tokenizer验证模板前缀稳定性和单批次损失。

## 5. 核验与代码职责

```bash
python -m unittest discover -s tests -v
python scripts/smoke_check.py --db runtime/corpus.sqlite
```

本次17项工程测试通过，真实种子120条重新核验、四主题查询及金额条件算术烟测通过；本地API正常问答与5类错误响应通过。测试夹具全部为自编工程样本，不是法律金标准，也不计入训练数据。详见[验证记录](验证记录.json)。

| 文件 | 职责 |
| --- | --- |
| legalqa/corpus.py | 来源原件、完整段落、哈希、隔离和SQLite快照。 |
| legalqa/retrieval.py | 固定中文字符与二元词分词、BM25、可选dense/RRF/reranker。 |
| legalqa/agent.py与tools.py | 事实白名单、主题路由、追问、受限工具与调用预算。 |
| legalqa/validation.py | 完整原文、标题、条号、版本、来源、哈希和快照硬检查。 |
| legalqa/models.py | Qwen、OpenAI兼容接口与BGE真实适配器。 |
| legalqa/training.py | 数据准入检查、QLoRA与adapter保存。 |
| legalqa/cli.py与service.py | 命令行与本地JSON API。 |
| tests与scripts | 工程负例、真实资料烟测。 |

逐模块需要补充的数据、配置、人工复核、评测和验收条件见上级[实施清单](../实施清单.md)。

## 6. 文档PDF重建

两份PDF分别对应上级技术方案.md与实施清单.md；排版保留中文与Latin嵌入字体、章节书签和来源链接。重建与完整性检查不需要模型依赖：

```bash
python -m pip install -e '.[documents]'
python scripts/render_documents.py
python scripts/check_documents.py
```

排版需要DejaVu Sans和Droid Sans Fallback字体，本次执行环境已具备。核验报告与代表页预览保存在runtime/documents。文档检查比较正文、书签、字体与链接，不评定法律内容或模型效果；修改正文后应重新生成PDF并查看代表页。
