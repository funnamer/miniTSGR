# miniTSGR

miniTSGR 在 KuaiSearch-Lite 电商搜索日志上复现并扩展 TSGR 的生成式召回链路。项目用 BGE 商品向量构建语义索引，用 Qwen2.5-0.5B 从搜索请求生成商品 SID（Semantic ID），再查表得到召回候选。实验从 SID 分配开始，逐步比较训练数据规模、查询词分支、多行为监督、个性化 Pre-SFT、VRM 重排和 DPO。BM25、BGE 和混合召回作为对照。

miniTSGR 使用三级商品语义码。类目路径和类目内商品簇确定前两级，末级支持随机、全局点击和查询感知分配。Qwen 通过受约束的 Beam Search 生成合法 SID，查表去重后输出候选。项目还包含 RQ-VAE 码表、基于点击与购买的多任务监督、VRM 重排，以及 Pairwise 和 Listwise DPO。

## 技术路线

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

## 数据与模型

从 [KuaiSearch 数据集](https://huggingface.co/datasets/benchen4395/KuaiSearch/tree/main) 获取对应的 Lite 分区和 Full Recall。基础模型使用 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 和 [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)。下文列出了配置读取的本地路径。Lite Recall 和 Items 用于基础召回，Full Recall 用于扩量及 V3 请求历史，Users 用于画像，Rank 用于动态特征覆盖审计。

评估在验证集选模，在测试集复核。召回正例是点击与购买商品的去重并集，购买指标只在有购买的请求上汇总。指标实现见 [tsgr/evaluate.py](tsgr/evaluate.py)。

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

Pairwise 使用历史第 2,100 步的 SFT 模型。普通及加权 Listwise 的输出目录需要已有 rebuilt 的 `prepared/`、`index/`，并在 `models/v3_sft_presft-42/` 放入第 2,800 步导出的 `backbone.pt` 和标记 `step: 2800` 的 `manifest.json`。Rollout 脚本会按配置准备输入链接。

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
