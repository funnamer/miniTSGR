# miniTSGR

miniTSGR 在 KuaiSearch-Lite 电商搜索日志上复现并扩展 TSGR 的生成式召回链路。项目用 BGE 商品向量构建语义索引，用 Qwen2.5-0.5B 从搜索请求生成商品 SID（Semantic ID），再查表得到召回候选。实验从 SID 分配开始，逐步比较训练数据规模、查询词分支、多行为监督、个性化 Pre-SFT、VRM 重排和 DPO。BM25、BGE 和混合召回作为对照。

[技术路线](#技术路线) · [方法详解](#方法详解) · [数据与模型](#数据与模型) · [复现实验](#复现实验) · [产物与可视化](#产物与可视化)

## 技术路线

![TSGR 论文图 1，左侧为查询感知并行 SID 构建，右侧为生成召回与价值重排](pic/TSGR.png)

TSGR 原论文图 1 展示了查询感知的三级 SID 码表、分层 Beam Search 和价值感知重排模块。 [论文图 1](https://arxiv.org/html/2607.18796v2#S3.F1)

下图展示 miniTSGR 在 KuaiSearch-Lite 上的实现流程。

```mermaid
flowchart LR
    A[商品目录] --> B[BGE 商品向量]
    B --> C[类目与类目内聚类]
    H[早期点击日志] --> D[末级点击码表]
    C --> D
    E[Query 与请求前上下文] --> F[Qwen 生成 SID]
    D --> F
    F --> G[受约束 Beam Search 与商品查表]
    G --> I[原始召回候选]
    I --> J[VRM 同池重排对照]
    I --> K[用训练窗数据构造 DPO 偏好]
    I --> L[召回与购买评估]
    J --> L
```

## 方法详解

### 商品语义编码与查询路由

SID 由 **类目路径 → 类目内商品簇 → 簇内位置** 三级 token 组成。第一级取商品的公开三级类目路径，第二级在各类目内对冻结的 BGE 向量做 MiniBatchKMeans 聚类，必要时递归拆分到每簇最多 256 件。原始 Lite 编码商品标题，V3 重建版加入类目名称和品牌。末级位置指向簇里的具体商品。 [索引实现](tsgr/index.py) · [V3 商品特征](tsgr/product.py)

| 模式 | SID 分配 | 对照目的 |
| --- | --- | --- |
| `a` 随机 | 按固定种子打乱每簇商品，依次分配末级位置 | 建立无行为先验的基线 |
| `b` 全局点击 | 按早期全局点击数降序分配末级位置，同分按商品 ID | 与 A 配对，衡量全局点击先验 |
| `c` 查询感知（QP-SID） | 保留 B 的全局表，每簇再建最多三条代表词专用表 | 与 B 共用前两级及全局表，衡量加入词分支的增量 |
| `d` FORGE Random-5 | 在随机簇内顺序上循环分配 52 个末级位置，一个 SID 最多关联五件商品 | 对照允许多个商品共享同一 SID 的编码 |
| `rqvae` | 对冻结的标题向量做三级残差量化，再加一级桶内序号 | 对照由残差码本学习语义前缀的编码 |

C 对早期日志中的查询做 NFKC 规范化、小写转换和 Jieba 分词，统计每个词在簇内各商品上的点击。候选词的点击商品最多覆盖簇内 80% 的商品，按词点击总量取前三。当前查询若命中多个代表词，使用优先级最高的命中分支，否则回退全局表。同一商品可以因查询而改变末级位置，前两级保持一致。训练编码和推理查表共用这套路由。 [码表构建与路由](tsgr/index.py) · [RQ-VAE](tsgr/rqvae.py)

例如一个猫粮簇以「幼猫」为代表词。某件商品可以在全局表排第 8，在「幼猫」表排第 2。处理「幼猫猫粮」时，训练目标将它编码到位置 2，推理命中该词后也用同一张表把位置 2 还原为该商品。

扩量实验从相同训练窗补 Full Recall 请求并复用原码表，用于观察拓宽训练覆盖后的变化。平滑版再补早期点击，以 `词点击数 + m × 商品在簇内的加一平滑全局点击占比` 排序，发布配置使用 `m=50`。这给点击稀疏的词分支引入全局先验。平滑版同时调整过训练轮数，跨版本比较时应记录训练预算。 [扩量](tsgr/expand_lite.py) · [词表平滑](tsgr/smooth_terms.py)

### 生成器、Pre-SFT 与多行为监督

Qwen2.5-0.5B 接收 Query Prompt，逐级预测 SID token。原始 Lite 使用查询文本。V3 追加性别、年龄桶，以及请求前最近点击和购买商品各最多五个 SID。历史序列只读严格早于当前请求的交互，并使用全局表编码。当前目标按当前 Query 选择词分支。 [Prompt 与解码](tsgr/model.py) · [V3 历史构造](tsgr/product.py)

V3 先用五项 Pre-SFT 任务让模型学习商品文本、查询、行为历史和 SID 的对应关系，再对搜索请求做多行为 SFT。 [五任务样本构造](tsgr/presft_v3.py) · [Pre-SFT 训练](tsgr/presft_train.py)

| Pre-SFT 任务 | 输入 → 训练目标 |
| --- | --- |
| 商品编码 | 商品标题 → 全局分支 SID |
| 查询召回 | 查询 → 查询路由下的正例 SID |
| 个性化 | 查询、画像和请求前历史 → 正例商品标题 |
| 购买协作 | 同一用户最近一次不同商品的历史购买 SID → 当前购买商品 SID |
| 推荐 | 画像和请求前历史 → 当前正例 SID |

SFT 按层计算 token 交叉熵，对各层取平均，再按会话内各目标的权重和归一化。原始 Lite 消融比较单正例、等权多正例和点击／购买加权。V3 对有效曝光、点击、购买分别使用权重 1、2、3，同一商品取最高行为等级，也保留纯曝光请求。V3 将多个目标的共享 SID 前缀打包，用注意力掩码隔离不同分支。推理累加各级对数概率，按合法类目、簇和簇内位置约束 Beam Search。三级默认预算为 `[128, 256, 1000]`，查表去重后最多输出 1,000 件。 [训练损失](tsgr/train.py) · [候选导出](tsgr/retrieve.py)

### VRM 与固定候选池比较

VRM（Value-aware Ranking Module）用候选表示对请求隐状态做交叉注意力，再融合池化请求向量和商品特征。原始 Lite 的单头用 SID embedding 和 BGE 标题向量预测点击，可冻结生成器只训点击头，也可把点击损失加到生成损失上联合训练。V3 双头加入多字段 BGE 向量及类目、品牌、Seller embedding。CTR 用有效曝光对学习点击，CVR 用已点击对学习购买，重排分数为 `sigmoid(CTR logit) × sigmoid(CVR logit)`。 [排序模型](tsgr/model.py) · [训练入口](tsgr/train.py)

同池对照让同一个模型先按生成分数排序，再对完全相同的候选用 VRM 重排。池内商品固定且最多 1,000 件，HR@1000 衡量是否召回，Recall@50 和 PurchaseNDCG@20 则能反映重排对前列的影响。验证集用于选模型与步数，测试集用于复核。 [评估实现](tsgr/evaluate.py)

### DPO 与基于生成候选的错序筛选

DPO 用同一请求中的行为差异直接训练 SID 生成器。Pairwise 对一个优选商品和一个较弱商品计算相对同源 SFT reference 的 SID 对数概率差。Listwise 将同一优选商品和多个较弱候选组织为一组。普通 Listwise 从训练日志构造「购买优于仅点击」「点击优于纯曝光」，加权版用早期统计估计查询–商品质量，调整较弱候选的比较项。曝光是已有搜索系统的展示信号，可作弱监督。曝光相关偏好另有独立的数据构造入口。 [Pairwise](tsgr/dpo.py) · [Listwise](tsgr/listwise_dpo.py) · [奖励权重](tsgr/dpo_rewards.py) · [曝光偏好数据](tsgr/behavior_pairs.py)

Rollout Listwise 用固定的 SFT 检查点导出训练窗候选，再关联同请求的行为日志，构造三类偏好。每组包含一件优选和最多四件较弱候选，训练时三类关系各占相同的目标权重。

| 偏好 | 样本筛选 |
| --- | --- |
| 购买 > 仅点击 | 优先选第 21–50 名中被仅点击商品压住的购买商品，较弱项来自排在它之前的 Top 20 仅点击商品。 |
| 仅点击 > 纯曝光 | 在同一次请求内，用已点击但未购买的商品对比已曝光但未点击、未购买的商品。 |
| 已曝光 > 未曝光 | 原日志的曝光商品若在 SFT 候选中降到第 501 名或更后，就与候选尾部同样排在第 501 名或更后、且在该请求无曝光记录的商品构造偏好。 |

曝光按训练日志的曝光集合判定。导出清单会核对 SFT 检查点、数据和索引来源。 [训练候选导出](tsgr/export_train_candidates.py) · [Rollout 筛选](tsgr/listwise_dpo.py)

### 论文设置与本地实现

| 环节 | TSGR 淘宝实验 | miniTSGR |
| --- | --- | --- |
| 商品语义前缀 | 业务类目、同款簇与残差量化 | 公开类目路径及类目内 BGE 向量聚类 |
| Prompt 与 Pre-SFT | 查询、画像、行为历史；含共购协作与跨域推荐任务 | V3 用性别、年龄桶及请求前行为；协作和推荐监督均来自搜索日志 |
| VRM | 多时间窗行为及 Query–Item 共现等特征，PV／CTR／CVR 三头，按 PV × CTR 重排 | Lite 用点击单头；V3 用静态商品特征及 CTR／CVR 双头，按 CTR × CVR 重排 |
| 解码及评估 | 三级 Beam 预算 `[400, 400, 10000]` | 三级预算 `[128, 256, 1000]`，末级也屏蔽无效位置，评估包含前列召回和购买排序 |
| 偏好后训练 | 论文附录将 DPO 增强用于 GRPO 实验 | 独立离线 Pairwise／Listwise DPO，Rollout 版使用生成候选中的点击与购买错序 |

[TSGR 论文](https://arxiv.org/html/2607.18796v2#S3) · [OneSearch 的 Listwise DPO](https://arxiv.org/html/2509.03236v2#S3.SS4.SSS2)

### 检索基线与混合召回

BM25 以规范化和分词后的标题建 SQLite FTS5 索引。密集 BGE 基线用搜索指令编码 Query，以查询向量与全目录商品向量的点积取 Top K。两路 RRF 融合 BGE 和生成候选。三路方案再加入规范化后精确 Query 匹配的历史候选，历史表只读取 Stats 与 Train。融合权重在验证集调参桶选择，再用独立的验证确认桶检查。 [基线与两路融合](tsgr/retrieve.py) · [三路融合实现](improvements/fusion.py)

## 数据与模型

从 [KuaiSearch 数据集](https://huggingface.co/datasets/benchen4395/KuaiSearch/tree/main) 获取对应的 Lite 分区和 Full Recall。基础模型使用 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 和 [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)。下文列出了配置读取的本地路径。Lite Recall 和 Items 用于基础召回，Full Recall 用于扩量及 V3 请求历史，Users 用于画像，Rank 用于动态特征覆盖审计。

时间切分包括 Stats、Train、Validation 和 Test。Stats 用于点击码表，Train 用于生成监督和偏好构造。原始 Lite、扩量版和平滑码表版共用验证和测试请求，V3 重建版按 Query 长度上限 64 token 过滤。验证集用于选模，测试集用于复核。召回正例是点击与购买商品的去重并集，购买指标只在有购买的请求上汇总。指标实现见 [tsgr/evaluate.py](tsgr/evaluate.py)。

## 复现实验

### 环境与运行约定

在本目录运行命令。已有 `tsgr` Conda 环境的实测版本包括 Python 3.11、PyTorch 2.8.0+cu128、Transformers 4.57.3、NumPy 2.4.6、PyArrow 26.0.1、scikit-learn 1.9.1、Jieba 0.42.1 和 PyYAML 6.0.3。BM25 需要 Python SQLite 的 FTS5。全量构建、训练和密集检索建议在可见的 CUDA GPU 上运行。基础 Qwen 和 BGE 从以下本地目录离线加载。原始数据、基础权重和运行产物由工作区单独保存，Git 的忽略规则覆盖 `data/`、`models/` 和 `runs/`。

```text
models/bge-small-zh-v1.5/
models/qwen2.5-0.5b/
data/kuaisearch/{recall_lite,items_lite,users_lite,rank_lite}/train.jsonl
data/kuaisearch_full/recall/train.jsonl
```

```bash
conda activate tsgr
export TSGR_PYTHON="$(command -v python)"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
```

后续全量消融使用 [lite_ablations_seed42.yaml](configs/lite_ablations_seed42.yaml)，`seed: 42`、`seeds: [42]`、`microbatch: 128`、`effective_batch: 256`。训练、候选导出及汇总显式传 `--seed 42`。批量脚本内置同一参数。多份配置按 `--config` 的先后顺序覆盖。历史 `lite.yaml` 和 `lite_ablations.yaml` 保留原种子列表和 batch，已完成 checkpoint 沿用各自清单记录的训练配置。

`tsgr.exp` 提供 `prepare`、`index`、`rqvae-index`、`dpo-pairs`、`train`、`retrieve`、`evaluate`。训练或导出指定 `--mode`，汇总用 `--modes`，评估分区用 `--split validation|test`。同目录同清单产物会复用；调整了数据、码表或训练配置的复跑使用新 `output`。复用组合实验的已有权重或候选时，先用 `manifest.json` 确认输入及 checkpoint 来源。 [CLI 入口](tsgr/exp.py) · [产物发布与复用](tsgr/io.py)

### Smoke

Smoke 采样 50,000 件商品、2,048 个有正例的训练请求和 256 个有正例的验证请求。每种生成模型最多更新 12 次，只导出验证候选，可用于检查本地输入、训练、解码和汇总链路。

```bash
cfg=configs/smoke.yaml
python -m tsgr.exp prepare --config "$cfg" --seed 42
python -m tsgr.exp index --config "$cfg" --seed 42
for mode in a b c; do
  python -m tsgr.exp train --config "$cfg" --mode "$mode" --seed 42 || exit
done
for mode in a b c bm25 bge; do
  python -m tsgr.exp retrieve --config "$cfg" --mode "$mode" --seed 42 --split validation || exit
done
python -m tsgr.exp evaluate --config "$cfg" --seed 42 --split validation --modes a b c bm25 bge
```

### 原始 Lite 与全量消融

准备原始切分和索引用历史配置，以复用相同的产物清单。新训练用单种子全量配置。以下脚本依赖 `runs/lite/` 中的全量索引，最终测试阶段复用已经导出的 A/B/C、BM25 和 BGE 测试候选。空白工作区首次训练 A/B/C 或导出任一基线时，可将 Smoke 中的 train、retrieve 命令改用 `configs/lite_ablations_seed42.yaml`，并按需要指定分区。每个训练 worker 占一张卡，用 `TSGR_GPUS` 指定可用 GPU。

```bash
python -m tsgr.exp prepare --config configs/lite.yaml --seed 42
python -m tsgr.exp index --config configs/lite.yaml --seed 42

TSGR_GPUS=0,1 bash scripts/run_lite_ablations.sh presft
TSGR_GPUS=0,1 bash scripts/run_lite_ablations.sh multi
TSGR_GPUS=0,1 bash scripts/run_lite_ablations.sh vrm
TSGR_GPUS=0,1 bash scripts/run_lite_ablations.sh test
```

单独复跑 D 组可使用以下入口。冻结 VRM 若单独导出，需要先有同分区的 `weighted-42` 候选。直接汇总历史产物只需 `evaluate`。

```bash
cfg=configs/lite_ablations_seed42.yaml
python -m tsgr.exp train --config "$cfg" --mode d --seed 42
python -m tsgr.exp retrieve --config "$cfg" --mode d --seed 42 --split validation
python -m tsgr.exp evaluate --config "$cfg" --seed 42 --split validation --modes a b c d

# 验证后汇总测试
python -m tsgr.exp retrieve --config "$cfg" --mode d --seed 42 --split test
python -m tsgr.exp evaluate --config "$cfg" --seed 42 --split test --modes a b c d
```

### 扩量、词表、行为标签与 RQ-VAE

第一条命令以 `runs/lite` 为基础扩充训练数据并复用原索引。第二条读取扩展版并生成平滑码表。两版分别用各自的配置训练 B/C。验证后，可对同一批 checkpoint 把候选导出和汇总的 `--split` 切换到 `test`。

```bash
full_recall=data/kuaisearch_full/recall/train.jsonl
python -m tsgr.expand_lite --config configs/lite_expanded_seed42.yaml \
  --base runs/lite --full-recall "$full_recall"
python -m tsgr.smooth_terms prepare --config configs/lite_smoothed_terms_seed42.yaml \
  --base runs/lite_expanded_seed42 --full-recall "$full_recall" --prior-mass 50 --seed 42

for cfg in configs/lite_expanded_seed42.yaml configs/lite_smoothed_terms_seed42.yaml; do
  for mode in b c; do
    python -m tsgr.exp train --config "$cfg" --mode "$mode" --seed 42 || exit
    python -m tsgr.exp retrieve --config "$cfg" --mode "$mode" --seed 42 --split validation || exit
  done
  python -m tsgr.exp evaluate --config "$cfg" --seed 42 --split validation --modes b c || exit
done
```

词表诊断可把 `smooth_terms prepare` 改为 `compare`。行为标签脚本使用 GPU 0、1 并复用平滑版 B/C 的候选。RQ-VAE 脚本先构建量化码表，再训练和评估生成器，最终对照需要 B/C 弱曝光候选。正式测试入口分别接受 `test`。

```bash
bash scripts/run_lite_behavior_labels.sh validation
CUDA_VISIBLE_DEVICES=0 bash scripts/run_lite_rqvae.sh validation
```

### V3 数据、Pre-SFT 与后训练

V3 的配置依次是全量单种子、V3 固定索引、V3 rebuilt，再按实验叠加 Pre-SFT、生成对照或 DPO 配置。先准备 fixed 版的商品与请求上下文，随后构建它的多字段向量。rebuilt 使用这些商品产物。以下命令可单独准备数据和索引，继续使用五任务 Pre-SFT 路线。

```bash
fixed=(--config configs/lite_ablations_seed42.yaml --config configs/lite_v3_seed42.yaml)
rebuilt=("${fixed[@]}" --config configs/lite_v3_rebuilt_seed42.yaml)

python -m tsgr.exp prepare "${fixed[@]}" --seed 42
python -m tsgr.exp index "${fixed[@]}" --seed 42
python -m tsgr.exp prepare "${rebuilt[@]}" --seed 42
python -m tsgr.exp index "${rebuilt[@]}" --seed 42

TSGR_V3_TRAIN_GPU=0 bash scripts/run_lite_v3_presft.sh
TSGR_V3_TRAIN_GPU=0 bash scripts/run_lite_v3_generation_control.sh
```

`run_lite_v3_presft.sh` 构造五任务样本、训练 Pre-SFT 和历史静态联合对照并导出各分区结果。`run_lite_v3_generation_control.sh` 训练纯生成 SFT，并按历史协议导出第 2,100 步做同预算比较。三轮从头训练的独立实验入口为 [run_lite_v3_rebuilt.sh](scripts/run_lite_v3_rebuilt.sh)，含 fixed 与 rebuilt 多组流程的总入口见 [run_lite_v3.sh](scripts/run_lite_v3.sh)。不同训练协议使用各自的输出目录和输入链接。

Pairwise 使用历史第 2,100 步的 SFT 模型。普通及加权 Listwise 的输出目录需要已有 rebuilt 的 `prepared/`、`index/`，并在 `models/v3_sft_presft-42/` 放入第 2,800 步导出的 `backbone.pt` 和标记 `step: 2800` 的 `manifest.json`。Rollout 脚本会按配置准备输入链接，三类偏好的新产物写入 `runs/lite_v3_dpo_listwise_rollout_behavior_seed42/`。

```bash
# Pairwise，换成 top20 或 top20-long 可运行对应实验
TSGR_V3_TRAIN_GPU=0 bash scripts/run_lite_v3_dpo.sh prepare original
TSGR_V3_TRAIN_GPU=0 bash scripts/run_lite_v3_dpo.sh train original

# 同样支持 listwise、listwise-weighted、listwise-weighted-500
TSGR_V3_TRAIN_GPU=0 bash scripts/run_lite_v3_dpo.sh prepare listwise-500
TSGR_V3_TRAIN_GPU=0 bash scripts/run_lite_v3_dpo.sh train listwise-500

# Rollout 使用第 2,800 步导出的训练候选
TSGR_V3_EXPORT_GPUS=0,1 bash scripts/run_lite_v3_sft_train_candidates.sh
TSGR_V3_TRAIN_GPU=0 bash scripts/run_lite_v3_dpo.sh prepare listwise-rollout
TSGR_V3_TRAIN_GPU=0 bash scripts/run_lite_v3_dpo.sh train listwise-rollout
```

500 步脚本停在训练和训练中验证。选定已发布的 DPO 权重后，`run_lite_v3_dpo.sh test <variant>` 可导出该方案的测试候选及与对应 SFT 的对照。训练候选按请求分片导出。独立行为偏好构建可用 `bash scripts/build_lite_v3_behavior_pairs.sh logged`；`tail` 阶段需要 GPU 推理。 [DPO 批量入口](scripts/run_lite_v3_dpo.sh) · [行为偏好构建脚本](scripts/build_lite_v3_behavior_pairs.sh)

### 混合召回与测试

主入口的 `--mode rrf` 需要同分区 `weighted` 与 BGE 的候选。三路融合复用原始 Lite 索引及 `vrm_joint-42` 的原始生成排序，入口中固定种子 42。独立测试入口需要先生成验证选择 `selection.json`。

```bash
cfg=configs/lite_ablations_seed42.yaml
python -m tsgr.exp retrieve --config "$cfg" --mode rrf --seed 42 --split validation
python -m tsgr.exp evaluate --config "$cfg" --seed 42 --split validation --modes weighted bge rrf
python -m improvements.run all
# 完成验证选择后执行冻结方案的官方测试
python -m improvements.official --run
```

```bash
python -m unittest discover -s tests -v
python -m unittest improvements.test_fusion DataVisualization.test_snapshot -v
```

## 产物与可视化

| 目录或文件 | 内容 |
| --- | --- |
| `configs/`、`scripts/` | 原始、扩量、行为标签、V3 与 DPO 的配置及编排 |
| `tsgr/` | 数据准备、索引、训练、检索、指标及偏好构造 |
| `improvements/` | 混合召回实现 |
| `runs/<run>/prepared/` | 数据分区、商品目录、上下文与 `audit.json` |
| `runs/<run>/index/`、`products/`、`multifield/`、`rqvae_index/` | 向量、码表、逆向映射、路由与商品侧特征 |
| `runs/<run>/models/<mode>-42/` | 发布的 `backbone.pt`、可选 `ranker.pt`、训练历史、验证选点与输入清单 |
| `runs/<run>/models/checkpoints/` | 逐步快照，可核对未发布分支的历史验证点 |
| `runs/<run>/retrieval/<split>/` | 候选 ID、生成分数与分支，可含同池重排名单和曝光标签诊断 |
| `runs/<run>/reports/<split>/<id>/` | `metrics.json` 及逐请求指标，含覆盖、配对比较和耗时 |
| `runs/<run>/presft_data/`、`dpo_pairs*/`、`dpo_listwise*/` | 预训练任务及离线偏好表、审计与输入清单 |

启动本地站点后可访问训练曲线、测试评估和 Case 浏览。训练页可比较 loss、验证点和 checkpoint，测试页展示分布、配对差值与失败样本，Case 页支持按查询词、会话 ID、分区及行为查看日志商品。

```bash
python DataVisualization/server.py
# 主动刷新快照及逐请求分布
python DataVisualization/build_snapshot.py
```

站点监听 `127.0.0.1:18768`。远程运行时可用 SSH 转发 `-L 127.0.0.1:18768:127.0.0.1:18768`。页面“刷新快照”读取已有产物，逐请求分布依赖 PyArrow，Case 会话索引缓存于 `runs/kuaisearch_viewer/index.sqlite3`。Smoke 记录保存在其运行目录。 [观察站](http://127.0.0.1:18768/) · [训练与验证](http://127.0.0.1:18768/training/) · [测试评估](http://127.0.0.1:18768/test/) · [Case 浏览](http://127.0.0.1:18768/cases/)

## 维护者

[funnamer](https://github.com/funnamer)
