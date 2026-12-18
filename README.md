# 基于 Spark 与 DistilBERT 的大规模预训练语料质量评估与筛选

两轮实验使用同一组域名分区与样本。第一轮比较五种筛选方法、词元预算和单机聚合性能。第二轮对齐原文前缀，测量热运行耗时与进程树常驻内存。expected 目录保存原始运行的汇总指标，供复核。

## 运行环境

原实验采用 Linux x86_64、Python 3.9.25、OpenJDK 17、PySpark 3.5.6、PyArrow 21.0.0、Pandas 2.2.3、scikit-learn 1.6.1、XGBoost 2.1.4、PyTorch 2.6.0（CUDA 12.4）与 Transformers 4.48.3。语义编码使用一张共享的 RTX A6000，缺少 CUDA 时自动使用 CPU。基准使用 taskset 限定四个逻辑核心。全量数据在内存中处理，建议预留 32 GB 内存和 30 GB 磁盘。requirements.txt 记录第二轮完整依赖，含内存采样所用 psutil。

## 从仓库根目录复现

在装有 Java 17、Python 3.9 和 util-linux 的 Linux 上解压或克隆仓库。每次复现使用独立目录，运行脚本会更新同名输出。

~~~bash
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
bash run.sh
~~~

fetch.py 从 [FineWeb-Edu 英文教育价值标注集](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations) 与 [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) 的固定提交下载文件，逐一核对 inputs.sha256 中的 8 个分片和 5 个模型文件。数据集署名 HuggingFaceFW，许可 ODC-By。原实验经 HF Mirror 和 ModelScope 获取数据，镜像摘要与本地计算值一致。网络受限时可在运行前设置 HF_ENDPOINT=https://hf-mirror.com 并导出该变量，或按清单路径预置文件。

## 第一轮

1. prepare_experiment.py 处理 467424 篇网页。文本做 NFC 规范化和空白折叠，以 SHA-256 检查重复。按注册域名加种子 42 哈希取模 100，按 70、15、15 个桶划分训练、验证与测试。
2. run_experiment.py 按文本哈希固定抽取 20000、5000、5000 篇。评分至少 3 分记为正例。五种方法共用样本，在验证集最大化 F1，同分取较高阈值。TF–IDF 使用一元与二元词组，词表上限十万。提升树使用 200 棵树、深度 5、学习率 0.1。冻结编码器每批 32 篇，最多 256 个位置，内容向量均值接逻辑回归。
3. analyze_results.py 按域名配对重采样 1000 次，计算平均精确率差值区间及 10%、25%、50% 词元预算表现。run_ablation.py 在标准化结构特征上逐项删除特征，比较评分边界 3 和 2。
4. run_benchmark.py 调用 benchmark_worker.py，对 1、2、4、8 个分片分别计时五次，包含会话启动。核对记录数、评分总和与字符总数。

## 第二轮

matched_prefix_experiment.py 沿用第一轮样本，用分词器偏移量确定首个窗口的原文范围，重训词频模型。run_warm_benchmark.py 调用 warm_benchmark_worker.py，先运行 Pandas 再运行 Spark，各预热一次并连续测量五次，每约 0.1 秒采样进程树 RSS。

## 结果核对

主实验写入 run_20261216，补充实验写入 run_20261216_followup。各阶段日志保存在根目录。比较输出与 expected 下同名 JSON 文件。

| 核查项 | 原始记录 |
|---|---:|
| 有效网页数 | 467418 |
| 全文 TF–IDF 平均精确率 | 0.5516 |
| 冻结 DistilBERT 平均精确率 | 0.6615 |
| 前缀 TF–IDF 平均精确率 | 0.5452 |
| 测试集截断比例 | 74.74% |
| 八分片含启动中位耗时（Pandas / Spark） | 8.12 / 10.67 秒 |
| 八分片热运行中位耗时（Pandas / Spark） | 7.74 / 3.89 秒 |

教育价值来自教师模型评分。设备差异、系统缓存和并行调度会影响浮点末位和计时。复现时先核对分片摘要、有效记录数、样本标识和预测指标，再比较计时分布。
