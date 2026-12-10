# BlendTrace · SBI 的 Mac 复现

复现对象是 Kaede Shiohara、Toshihiko Yamasaki 的 [Detecting Deepfakes with Self-Blended Images](https://openaccess.thecvf.com/content/CVPR2022/papers/Shiohara_Detecting_Deepfakes_With_Self-Blended_Images_CVPR_2022_paper.pdf)（CVPR 2022）。[官方补充材料](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Shiohara_Detecting_Deepfakes_With_CVPR_2022_supplemental.pdf)提供表 8–9。

## 在这台 Mac 上运行

在项目根目录使用已安装的 Python 3.12 虚拟环境。

~~~bash
.venv/bin/python -m blendtrace doctor
.venv/bin/python -m blendtrace smoke --device auto
~~~

也可以给自己的视频打分。

~~~bash
.venv/bin/python -m blendtrace video /绝对路径/示例.mp4 \
  --weights weights/FFraw.tar --device auto --out runs/my-video.json
~~~

CPU 和 MPS 都已通过端到端示例。已有本地验证记录保存在 `runs/smoke-mac/smoke.json` 和 `runs/smoke-metal/smoke.json`，运行自检会生成新的本地记录。Metal 运行使用 380×380、ImageNet 初始化和一轮 SAM 训练。两次运行都覆盖 Dlib/RetinaFace、SBI 样本生成、训练、权重保存与重新加载、视频评分、AUC/AP 和 Grad-CAM++。自检使用 scikit-image 的公开 NASA 宇航员照片构造短片，训练和验证共用同一张底图。它验证数据能走完整个流程，正式结果需要论文数据集。

新环境用以下命令重建。脚本将依赖装入当前项目，固定官方代码提交并校验权重 SHA-256。dlib 需要本机 Xcode Command Line Tools 和 CMake。如果缺少命令行工具，先安装 Xcode Command Line Tools。

~~~bash
bash scripts/setup-macos.sh
~~~

## 公开真假视频实测

在项目根目录执行下列命令即可用官方 `FFraw.tar` 权重评测两段样例。脚本会复用 `examples/public-video-check/` 中已有的 MP4，缺文件时从作者公开仓库下载固定版本，并校验 SHA-256。每次运行都会在 `runs/public-video-demo/` 下创建独立目录，保存两个视频的逐帧结果。

~~~bash
bash scripts/run-sbi-demo.sh
~~~

Apple Silicon 上可以用 `bash scripts/run-sbi-demo.sh --device mps --retina-device mps` 加速。两段样例来自 Groh 等人公开的研究材料，同一位人物出现在两段不同的原始片段中。 [研究论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8740705/) · [研究方标签清单](https://github.com/mattgroh/cognitive-science-detecting-deepfakes/blob/b482f95a0168a227c8dcc9472de5574b9e5afd1d/replication/Table3.csv)

| 样例及公开标签 | Mac 实测判假分数 | 有效帧 |
| --- | ---: | ---: |
| [真实视频 Kim_10s_b.mp4](https://github.com/mattgroh/cognitive-science-detecting-deepfakes/blob/b482f95a0168a227c8dcc9472de5574b9e5afd1d/videos/Kim_10s_b.mp4) | 0.114049 | 32/32 |
| [伪造视频 Kim_10s_a.mp4](https://github.com/mattgroh/cognitive-science-detecting-deepfakes/blob/b482f95a0168a227c8dcc9472de5574b9e5afd1d/videos/Kim_10s_a.mp4) | 0.006872 | 32/32 |

CPU 和 Metal 复核结果在表格精度下一致。两段视频都成功评分，但真实视频的判假分数更高。以 0.5 作为演示阈值时，伪造视频会被漏检。这组结果可以作为失败案例，论文 AUC 仍需在对应的完整官方测试集上计算。

## 下载官方数据

优先申请 Celeb-DF v2，拿到数据后可直接使用现有权重复现论文表 1 的这一列。同时申请 FF++，用于原版重训、按伪造方法评测和后续共性线索实验。FF++ 表单需要填写院校、指导老师姓名和邮箱，以及课程研究用途。 [FF++ 官方申请表](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform)

| 数据 | 发布入口 | 放置位置与测试口径 |
| --- | --- | --- |
| Celeb-DF v2 | [官方说明](https://github.com/yuezunli/celeb-deepfakeforensics#download) · [腾讯问卷](https://wj.qq.com/s2/8540155/b5d9/) | 解压到 data/Celeb-DF-v2。保留 List_of_testing_videos.txt 和 Celeb-real、Celeb-synthesis、YouTube-real 三个目录。评测使用清单中的 178 真、340 假。 |
| FF++、DFD、FaceShifter | [FF++ 发布方申请](https://github.com/ondyari/FaceForensics#access) · [官方划分](https://github.com/ondyari/FaceForensics/tree/master/dataset/splits) | 解压到 data/FaceForensics++，保留 original_sequences、manipulated_sequences 的目录结构。FF++ 用官方 test.json，原版论文评测选 raw。 |
| DFDC 与 DFDC Preview | [Meta 数据页](https://ai.meta.com/datasets/dfdc/) · [DFDC Kaggle](https://www.kaggle.com/c/deepfake-detection-challenge) | DFDC 使用 data/DFDC/labels.csv 与 videos/，对应公开测试集 2,500 真、2,500 假。Preview 使用 data/DFDCP/dataset.json 中的 test 划分，276 真、501 假。 |
| FFIW-10K | [官方仓库](https://github.com/tfzhou/FFIW#dataset) | 按 [SBI 目录说明](https://github.com/mapooon/SelfBlendedImages/blob/master/data/datasets.md) 放到 data/FFIW/FFIW10K-v1-release。使用 source/val/videos 和 target/val/videos，各 250 段。 |
| DeeperForensics-1.0 | [官方数据页](https://github.com/EndlessSora/DeeperForensics-1.0/tree/master/dataset) | 用 CSV 指定 140 段 FF++ c23 真视频及其 140 段 end_to_end 假视频。 |

数据可以保存在别处，用 --data-dir 指向这些目录的共同父目录。自定义 CSV 的表头为 path,label,method，其中 label 为 0 真、1 假，method 可省略。相对路径以 CSV 所在目录为准。正式表格请保留数据版本、清单以及运行生成的指标和逐视频分数。

## 复现官方权重的评测

两份 SBI 权重已在本项目的 weights/ 目录。FFraw 是作者示例采用的主基线。模型默认从 32 个等距位置采样，保留大于等于该帧最大脸框一半面积的人脸，按每边 12.5% 扩边裁剪。每帧取最大假分，跨有效帧取平均。无有效人脸时，分数记为 0.5。解码失败也保留 0.5，并在输出中标为 read_error。

~~~bash
.venv/bin/python -m blendtrace evaluate --dataset CDF \
  --weights weights/FFraw.tar --device auto --out runs/cdf-ffraw

.venv/bin/python -m blendtrace paper-eval --weights weights/FFraw.tar \
  --df1-manifest /绝对路径/df1-test.csv --device auto --out runs/paper-ffraw
~~~

当某项数据缺失时，paper-eval 仍评测就绪的数据，并把缺失项写进 paper-eval.json。每个正式测试集会核验论文的样本数，FF++ 同时生成按伪造方法的结果。每次运行保存 scores.csv 和 metrics.json。中断后可在同一输出目录重跑，复用已评分的视频。探索性子集可加 --allow-subset，输出会标明它是子集。

论文在 Celeb-DF v2 报告 93.18% 视频级 AUC，作者仓库使用公开 FFraw 权重复测为 93.82%，FFc23 为 92.87%。本项目的正式值待官方数据到位后实测，以运行生成的 metrics.json 为准。 [论文表 1](https://arxiv.org/html/2204.08376v1#S4) · [作者仓库复测结果](https://github.com/mapooon/SelfBlendedImages#test)

默认用 CPU 执行 RetinaFace。可通过 --retina-device mps 将 RetinaFace 的网络前向移到 Metal，框解码和 NMS 仍在 CPU。CPU 与 MPS 的细小数值差异可能影响靠近阈值的检测框，比较模型时固定同一设备设置。

## 按论文逐项运行和验收

`paper-run` 覆盖 SBI 自身的表 1–9、图 4–6、第 4.3 节的 LipForensics DFDC 子集，以及第 5 节的整图生成实验。表 1、2、9 各保存一组官方 `FFraw` 权重复测和一组独立重训结果。表 3–8 按论文条件训练相应的生成策略、消融或骨干，并评测相应的测试集。

~~~bash
# Mac 本地全流程自检，运行所有配置，使用少量自建视频和一轮训练
.venv/bin/python -m blendtrace paper-run --smoke --device mps --retina-device mps \
  --out runs/paper-smoke

# 检查正式数据及划分，生成逐项缺失报告
.venv/bin/python -m blendtrace paper-run --check --out runs/paper-check

# 正式运行，重复同一命令可从已有的预处理、训练权重和视频分数继续
.venv/bin/python -m blendtrace paper-run --device mps --retina-device mps \
  --data-dir data --out runs/paper-formal
~~~

没有可用 Metal 时，将两个设备参数设为 `cpu`。可以用 `--tables 1 2` 先运行主基准，或用 `--tables 3 4 5 6 7 8 9 figures limitations` 选择剩余项目。正式配置默认使用 100 轮、380×380、训练批量 32、每段视频最多 8 帧训练和 32 帧评分。内存不足时可用 `--train-batch-size` 调小训练批量，并在报告中记录这一差异。整套重训和大规模评测的耗时与存储量显著高于自检。

| 清单 | 来源及放置要求 |
| --- | --- |
| 表 6 的 CDF、DFDCP、FFIW 训练和验证数据 | 如有对应划分，可在 `data/manifests/` 放入 `CDF-train.csv`、`CDF-val.csv` 等成对清单。没有指定清单时，从发布数据的真实训练视频中按随机种子划分，生成 `splits/` 下的清单。程序检查与测试集的重叠，并记录这是本项目生成的划分。 |
| DFDC 的 LipForensics 子集 | Mac 安装脚本会下载作者公布的 `data/manifests/dfdc_all_vids.txt`，含 3215 个视频名。评测仍需 DFDC 视频和官方标签。如果数据放在外置盘，可以用 `--manifests` 指向现有的清单目录。 |
| DeeperForensics-1.0 | 在 `data/manifests/DF1.0-test.csv` 列出 FF++ 官方测试划分的 140 段 c23 原片和对应的 140 段伪造视频。 |
| 整图生成局限 | 在 `data/manifests/full-image-synthesis.csv` 列出来自 FFHQ 和 StyleGAN 的 20,000 张图像。记录选样和生成模型版本。论文未公布逐图清单，按相同规模和来源重做。 |

CSV 使用 `path,label,method`，其中 `label=0` 表示真实样本，`label=1` 表示伪造样本，`method` 可省略。相对路径以清单所在目录为准。

`paper-run.json` 保存逐项状态、划分来源、图和局限实验。 `table-results.csv` 保存论文值、实测值、百分点差和原始评测文件路径。 `measured` 表示已运行正式配置并产出指标， `smoke` 表示已在自建样例上验证流程， `blocked` 和 `failed` 行包含具体原因。退出码 2 表示有数据或权重缺项，退出码 1 表示有运行失败。

BI、I2G 和部分对照依据论文描述实现，图 4–6 使用当前测试集选样。表 1、2 的第三方方法数字保留为文献参考。表 1 中标星的 FTCN 实验也需要单独运行其上游工程，上游推理脚本依赖 CUDA。 [FTCN 官方推理说明](https://github.com/yinglinzheng/FTCN#inference-using-pretrained-model-on-raw-video)

## 从 ImageNet 初始化训练 SBI

以下命令以 FF++ raw 真实视频为输入。预处理保留有 Dlib 81 点和 RetinaFace 检测框的帧，训练从每个视频等距选最多 8 张有效帧。正式配置是 100 轮、380×380、每批 32 张图，SAM 包装 SGD，初始学习率 0.001。Mac 内存不足时可显式降低批量，训练配置文件会记录实际值。

~~~bash
.venv/bin/python -m blendtrace prepare --split train --out prepared/ff-raw-train
.venv/bin/python -m blendtrace prepare --split val --out prepared/ff-raw-val

.venv/bin/python -m blendtrace train \
  --train-data prepared/ff-raw-train --val-data prepared/ff-raw-val \
  --device auto --out runs/train-sbi-raw
~~~

训练按验证 AUC 保留最好的五份权重，再从这五份中选训练轮次最晚的一份，记录在 training.json 的 selected 字段。last.tar 保存继续训练所需状态。恢复时在原训练命令追加 --resume runs/train-sbi-raw/last.tar，保持同一配置和输出目录。用选中的 checkpoint 运行 evaluate 或 paper-eval 即可评测重训模型。

## 论文实验与命令对应

| 论文内容 | 对应入口与复现范围 |
| --- | --- |
| 表 1、2、9：SBI 跨库、按伪造方法和补充评测 | paper-eval 或 evaluate。原论文中引用的第三方方法数值按原来源对照。 |
| 表 3：Xception + SBI / BI | 两次 train 使用 --architecture xception --optimizer adam，分别指定 --generation sbi 或 bi，然后在 FF++ 上评测。 |
| 表 4：ResNet-34 + SBI / I2G | 两次 train 使用 --architecture resnet34 --optimizer adam，分别指定 --generation sbi 或 i2g，然后评测 CDF、DFDC、DFDCP。可以用 --schedule pcl 复现 PCL 文中描述的预热和末段线性衰减做一组独立对照。 |
| 表 5：源、目标增强及几何变换消融 | 对照使用 --ablation none，其他四组分别为 no-source、no-target、no-source-target、no-resize-translation。对同一批测试视频评测。 |
| 表 6：更换训练数据 | FF++ 走官方划分。CDF、DFDCP、FFIW 的各组训练与验证清单通过 prepare --manifest 导入，保持来源一致且和测试清单分离。作者仓库只公开了 FF++ 的原始训练路径，其他训练集的作者级逐视频划分需要另外核对。 |
| 表 7：更换骨干 | --architecture 选择 resnet50、resnet152、xception、efficientnet-b1、efficientnet-b4。对照实验统一记录输入尺寸和初始化权重版本。 |
| 表 8：BI 扩展实验 | --generation bi、bi20、sbi-bi、bi-st 分别对应近邻 100、近邻 20、与 SBI 混训、BI 加源或目标增强。 |
| 图 4–6：样本、显著图、特征分布 | preview 输出原图/SBI 对，cam 输出 Grad-CAM++，embedding 输出 t-SNE。对照模型可用 FF++ 真假训练集经 prepare --include-fakes 预处理，再用 train --generation supervised 训练。 |
| 第 5 节：整图生成局限 | evaluate-images 接收 FFHQ 与 StyleGAN 图像清单，输出图像级 AUC/AP。原文使用 20,000 张图，复现该表述时需有相同取样和模型设置。 |

BI 与 I2G 是依据论文和作者引用的实现搭建的独立实验入口。BI 使用对齐后的关键点近邻配对，I2G 使用论文描述的跨视频配对、粗网格形变和多种混合方式。实现细节、确切样本和超参数与作者未发布的实验脚本可能不同。这些入口产生本项目的对照结果。论文引用的其他检测器，例如 FTCN、LipForensics 和 PCL 完整模型，仍使用各自作者的工程。本项目复现 SBI 自身的协议和对照条件。

~~~bash
.venv/bin/python -m blendtrace preview --prepared prepared/ff-raw-val --out runs/sbi-pairs
.venv/bin/python -m blendtrace cam /绝对路径/视频.mp4 --frame 0 --out runs/gradcam.png
.venv/bin/python -m blendtrace embedding --manifest /绝对路径/frames.csv --out runs/tsne.png
.venv/bin/python -m blendtrace evaluate-images --manifest /绝对路径/images.csv --out runs/full-image
~~~

embedding 清单使用 path,group，例如 Real、DF、F2F、FS、NT、SBI。用两个模型重复命令，就能按图 6 的思路比较特征分布。

## 共性特征、可解释性和鲁棒性实验

此实验使用 FF++ c23 的官方训练和验证划分。固定原版 `FFc23` 骨干，将四种伪造方法轮流留出。对照同一目标视频的原片与伪造片，从其余三种方法中选取激活变化方向一致的通道，再用训练样本的 JPEG 视图筛选较稳定的通道。实验输出包含未见方法的 AUC/AP、通道方向一致率、压缩前后的指标、逐帧遮挡分数以及有符号贡献图。

~~~bash
.venv/bin/python -m blendtrace.feature_study --device mps --retina-device mps
.venv/bin/python -m blendtrace.shared_features
.venv/bin/python -m blendtrace.explain_study --device mps
.venv/bin/python -m blendtrace.paired_explanations --device mps
.venv/bin/python -m blendtrace.video_stress --device mps --retina-device mps
.venv/bin/python -m blendtrace.feature_study --confirm-from runs/shared-features/manifest.json \
  --out runs/shared-features/confirmation --val-pairs 16 --device mps --retina-device mps
.venv/bin/python -m blendtrace.confirm_study
~~~

全视频压缩实验需要带 `libx264` 的 FFmpeg。没有 Metal 时可将设备参数改为 `cpu`，并为特征提取、统计和解释命令使用同一个新 `--out` 目录。默认实验指定 24 对训练视频、20 对验证视频和每段 4 帧，产物写到 `runs/shared-features/`。该抽样用于开发验证，论文表 2 另用 FF++ raw，完整 c23 测试集用于定型后的统一评测。

## 代码与权重来源

- [SBI 官方仓库](https://github.com/mapooon/SelfBlendedImages/tree/d6d9a351f32334ae9a3a250872c05836e0dd0f2c) 保存在 vendor/sbi，包含原许可和提交记录。
- [SBI 官方预训练权重](https://github.com/mapooon/SelfBlendedImages#2-pretrained-model) 与 [作者指定的 RetinaFace 权重实现](https://github.com/ternaus/retinaface)。
- [SBI 训练使用的 81 点 Dlib 模型](https://github.com/codeniko/shape_predictor_81_face_landmarks) 和 [SBI 作者引用的 Face X-Ray 掩码实现](https://github.com/AlgoHunt/Face-Xray/tree/ab1ea187bb1867c2246339c26d0237eece0f1dd6)。
- [I2G 原论文](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhao_Learning_Self-Consistency_for_Deepfake_Detection_ICCV_2021_paper.pdf)。

## 网页实验工作台

完成 `scripts/setup-macos.sh` 并安装 Node.js 和 npm 后，在项目根目录启动本地服务。前端使用 Vue 3 和 Vite，需要 Node.js 20.19+ 或 22.12+。启动脚本会在首次运行或锁文件更新时安装前端依赖，并构建页面。

~~~bash
bash scripts/run-web.sh
~~~

浏览器打开 `http://127.0.0.1:8000`。选取本地 MP4 或选择已下载的公开样例，再点击「开始检测」。页面显示 `FFc23` 模型的 32 帧采样进度、视频级分数、逐帧分数和三个最高分帧的 Grad-CAM++ 热图。热图叠在原视频坐标上。视频和检测产物写入 `runs/web/`。如需更换端口，可运行 `bash scripts/run-web.sh 8765`。模型默认按本机能力选择设备，也可用 `BLENDTRACE_DEVICE=cpu BLENDTRACE_RETINA_DEVICE=cpu` 指定 CPU。

「实验结果」页面读取 `runs/ff-c23-baseline/metrics.json`。结果未齐备时显示已评分数量，完整结果到位后显示整体和各伪造方法的 AUC/AP。

开发前端时，让本地服务运行在默认的 `8000` 端口，再在另一个终端运行 `npm --prefix web/frontend run dev`。打开 `http://127.0.0.1:5173` 即可热更新页面，Vite 会将 `/api` 请求转发给本地服务。

| 层 | 目录 | 职责 |
| --- | --- | --- |
| 前端 | `web/frontend/` | 视频选择和预览、任务进度、时间轴与实验结果 |
| 后端 | `web/backend/` | 本地 HTTP API、上传校验、任务排队、结果文件读取 |
| 检测核心 | `blendtrace/` | SBI 推理、视频评分和 Grad-CAM++，同时服务 CLI 和网页 |
