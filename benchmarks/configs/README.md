# 单轮基准与离线核验

[phase1.json](phase1.json) 将输入长度与输出上限视作一对，再与并发、模型和引擎做笛卡尔积。运行、续跑、审计和看板使用同一份配置。每轮结果只包含当前清单对应的测量。

## 先检查计划

```bash
weaveinfer benchmark run --config benchmarks/configs/phase1.json --dry-run
```

该命令只检查矩阵和配置，输出 252 组、16,128 条计划计时请求，不加载权重、不启动服务、不创建运行目录。`weaveinfer` 是本项目的引擎标识，`installed` 在创建计划时解析为本地包版本。版本号从此固定，外部引擎也须符合配置中的版本。独立对照时，可将 `engines.weaveinfer` 设为明确的版本号，再向 `run` 传入 `--source` 指向对应的源码检出目录。

## 采集与续跑

服务在 Linux 主机上按模型和引擎依次启动并独占 GPU。提前准备本地缓存的固定修订权重及两套外部解释器。从仓库根目录执行以下命令。

```bash
weaveinfer benchmark run --config benchmarks/configs/phase1.json --run-id phase1-new \
  --hub "$HF_HOME/hub" --vllm-python results/all5090/vllm-env/bin/python \
  --sglang-python results/all5090/sglang-env/bin/python
weaveinfer benchmark resume --run-id phase1-new
```

默认路径为 `results/<run-id>`。可用 `--root` 切换父目录，续跑和核验时传入相同路径。首次运行将解析后的参数、模型修订和源码指纹写入 `manifest.json`。新运行需要未占用的 ID。使用 `--limit 1` 可先跑一个配置。运行期间在此目录创建 `pause` 文件可在下个配置前暂停，继续前移走该文件。

成功组通过请求、计数和轨迹校验后才会写入 `complete.json`。失败、暂停和只生成部分摘要的组可以重试。已完成组的原始记录或源码变动时拒绝续跑。执行阶段遇到引擎错误会保留该次尝试并继续独立组合。已确认架构不支持的配置只记录为 `unsupported`，不计为零。Nemotron 的 SGLang 分词路径使用独立副本，在当前运行目录校验每条原始 token ID。单轮短测按实际输出计数，遇到 EOS 可以提前结束。正式多轮测试仍可使用 `weaveinfer suite`。

## 离线报告

```bash
weaveinfer benchmark validate --run-id phase1-new
weaveinfer benchmark report --run-id phase1-new
```

两条命令都会检查输入指纹、测量值、请求及 WeaveInfer 的步骤轨迹。未完成的数据会返回非零状态，报告中保留缺失组。完整导出位于 `results/phase1-new/report/`，包含独立的 `dashboard.html`、各组数据、配对对比、执行步骤与启动记录，可通过 `report --output` 另选目录。

## 回放已有服务

已启动独立服务时，可使用 HTTP 回放子命令。它支持并发、泊松到达和轨迹回放，不启动或重启服务。

```bash
weaveinfer benchmark replay --url http://127.0.0.1:8080/v1/completions \
  --model Qwen/Qwen3-4B --concurrency 4 --requests 64 --output results/replay
```

若本轮没有通过核验的 WeaveInfer 组，导出的 `steps.csv` 只包含表头，避免沿用上一轮的步骤数据。
