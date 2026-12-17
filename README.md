# MOZI Train Console

在自己的电脑上用 Docker 跑的一个网页后台，把 [mozi_rl](https://github.com/ZhibanpandaRobot/mozi_rl) 的远程训练流程集成到一个页面里：选模型和任务、设训练步数、一键在 GPU 服务器上启动、看进度和奖励曲线、拉取结果，再把策略渲染成视频，播放时同步显示每个关节的角度、限位、角速度、力矩和 3D 骨架。

训练始终在远端服务器上跑（通过 ssh），本机只需要 Docker。关掉网页或停掉容器都不会中断训练。

![训练页](docs/images/train.png)

## 功能

界面固定为一屏，不需要滚动页面：顶部一行是标签页和服务器状态，每个区块在自己内部滚动，内容多的地方拆成子标签。快捷键 `1`–`5` 切换标签页。

| 页面 | 能做什么 |
|---|---|
| 🚀 训练 | 左：选任务（SuperMimic 舞蹈 / Walk 行走）、动作或续训起点、训练轮数 / 并行环境数 / 保存间隔，预览命令后在远端后台启动。中：任务卡片（轮次进度、平均奖励、停止、拉取）。右：选中任务的「曲线 / 日志 / 参数」子标签 |
| 📦 结果 | 子标签「策略 / 运行目录 / Checkpoint / 本机 / 回收站」：对策略「生成回放」，walk checkpoint 导出成 `policy.json`，把运行目录拉到本机（默认跳过中间 checkpoint），🗑 删除运行目录、checkpoint、本机副本；右侧显示传输进度 |
| 🎬 回放 | 一屏五格：回放列表、视频、3D 骨架（可拖动旋转）、当前帧关节表（角度、限位内位置、角速度、力矩）、关节曲线（点击跳帧），全部逐帧同步 |
| 🧠 推理 | 选一个策略，看模型的输入输出：ONNX 的输入 / 输出张量和形状、网络层宽度和参数量；「观测布局」把输入向量逐段拆开（哪几维是什么量、几步历史、单位）；「动作映射」列出每个关节的默认角、action_scale、可达目标角、限位和固件 Kp；「逐帧数据」回放渲染时策略实际收到的 obs（热图，悬停看数值）和输出的动作、换算出的目标角、实际角、参考角 |
| 🖥 服务器 | GPU 型号 / 显存 / 利用率和 GPU 上的进程，训练环境检查，以及只读显示的其他训练进程 |

![回放页](docs/images/replay.png)

> 截图里的策略只训练了 60 轮，用来演示流程。

![服务器页](docs/images/server.png)

![推理页 · 逐帧数据](docs/images/infer.png)

![推理页 · 观测布局](docs/images/infer_obs.png)

> 「逐帧数据」来自渲染回放时记录的 `io.f32`：每一步把送进 ONNX 的 obs 和它的输出原样存下（`render_rollout.py` 包装了 `onnxruntime.InferenceSession.run`）。旧版本渲染的回放没有这个文件，重新「生成回放」即可。

## 工作方式

```
MacBook ─ Docker 容器（本页面，Python 标准库）
            │  ssh（复用 ~/.ssh 和 Mac 的 ssh-agent）
            ▼
GPU 服务器 ─ <workspace>/<console_dir>/agent.py      状态 / 启动 / 停止 / 日志（只用系统 python3）
           ─ <workspace>/<console_dir>/render_rollout.py  无头渲染：视频 + 每帧关节数据
           ─ <workspace>/<repo>   mozi_rl，训练产物照旧写在 rl/runs/…
```

- 每个任务在远端是一个独立进程组（`setsid` + `nohup`），日志、PID、退出码都放在 `<console_dir>/jobs/<任务ID>/`。
- 「停止」只向本后台启动的那个进程组发 SIGINT（20 秒后 SIGTERM），不会碰 GPU 上的其他进程。
- 回放视频由 `render_rollout.py` 生成：它运行仓库自带的 `tools/sim2sim.py`，只是把 3D 窗口换成离屏录制。每个策略步（50 Hz）写一帧视频和一行关节数据，所以视频第 i 帧和关节数据第 i 行是同一时刻。渲染完成后自动拉回本机 `data/renders/`。
- 后台不修改 mozi_rl 仓库里的任何文件。

## 快速开始

### 1. 准备远端

在 GPU 服务器上按 mozi_rl 文档装好训练环境（`tools/set_up.sh`，conda 环境默认叫 `mozi_train`）。远端还需要 `ffmpeg`（渲染视频用）和系统自带的 `python3`。

确认本机能免密码登录：

```bash
ssh my-gpu-server true
```

### 2. 写配置

所有连接方式和路径都在一个文件里：

```bash
git clone https://github.com/Mafumaful/mozi-train-console.git
cd mozi-train-console
cp config.example.toml config.toml
```

至少改这几项（`config.toml` 已在 `.gitignore` 里，不会被提交）：

```toml
[remote]
ssh_host = "my-gpu-server"        # ~/.ssh/config 里的 Host 别名，或 user@host
workspace = "/home/me/mozi_ws"    # 远端工作区（绝对路径）
repo = "mozi_rl"                  # 相对 workspace 的 mozi_rl 路径
conda_root = "miniconda3"         # 相对 workspace 的 conda 安装目录
conda_env = "mozi_train"
env_script = ""                   # 可选：先 source 的脚本，比如设置缓存目录的 env.sh
```

其余项（默认训练轮数、渲染分辨率、本机端口等）见 [config.example.toml](config.example.toml) 里的注释。

### 3. 启动

```bash
docker build -t mozi-train-console .
mkdir -p data
docker run -d --name mozi-train-console --restart unless-stopped \
  -p 127.0.0.1:8090:8090 \
  -v "$PWD/config.toml:/app/config.toml:ro" \
  -v "$PWD/data:/data" \
  -v ~/.ssh:/ssh-host:ro \
  -v /run/host-services/ssh-auth.sock:/run/host-services/ssh-auth.sock \
  -e SSH_AUTH_SOCK=/run/host-services/ssh-auth.sock \
  mozi-train-console
```

打开 <http://localhost:8090>。也可以用 `docker compose up -d --build`，效果相同。

几点说明：

- `~/.ssh` 只读挂载，容器启动时复制一份到容器内并修正权限；macOS 专用的 `UseKeychain` 选项会被忽略。
- `/run/host-services/ssh-auth.sock` 是 Docker Desktop for Mac 转发 Mac ssh-agent 的固定路径。密钥只在 agent / 钥匙串里（或有密码）时必须加这一行；Linux 上改成 `-v $SSH_AUTH_SOCK:/ssh-agent -e SSH_AUTH_SOCK=/ssh-agent`。
- 端口只绑定到 `127.0.0.1`，局域网里其他机器访问不到。页面能在远端启动和停止任务，不要直接暴露到公网。
- 拉回来的结果和回放视频在本机 `./data` 下（`results/`、`renders/`），操作历史在 `data/log/*.jsonl`。

更新代码后重新 `docker build`，再 `docker rm -f mozi-train-console` 并重新执行上面的 `docker run`。

## 使用流程

1. **训练页**：先点「🩺 检查训练环境」，确认 torch / mujoco / mjlab 等都能导入、CUDA 可用。
2. 选任务和动作（或 walk 的续训 checkpoint），填训练轮数、并行环境数，展开「将要执行的命令」核对，点「🚀 开始训练」。显存低于 `min_free_vram_gb` 时会给出提醒。
3. 训练中在任务卡片看轮次进度和奖励，下方是奖励曲线和日志（每几秒自动刷新）。
4. **结果与导出页**：训练结束后 `policy.json` 会出现在列表里。点「🎬 生成回放」（walk 策略可以填速度指令 `vx vy yaw`），渲染完成后自动拉回本机。walk 的 `.pt` 可以先「📦 导出 policy」。
5. **回放 · 关节页**：选一个回放，播放或逐帧查看。勾选关节表里的关节加入曲线，骨架上对应的关节会高亮。

![结果页](docs/images/results.png)

## 转换旧动作文件（SuperMimic）

mozi_rl 自带的 11 个 `motion_reference/*/*.npz` 是按带夹爪的旧模型导出的，在 v1.1 模型上训练会报 `body name mismatch`。两个模型的 19 个关节完全相同，所以关节轨迹可以直接复用，只需用 v1.1 的正运动学重算各 body 的位置、姿态、速度和脚底点。[tools/convert_motion_v11.py](tools/convert_motion_v11.py) 就做这件事（调用仓库自带的 `retarget_core/exporter.py`），结果写到新的 `motion_reference/<名字>_v11/`，原文件不改：

```bash
# 在远端 mozi_rl 根目录、激活 mozi_train 环境后执行
python /path/to/convert_motion_v11.py              # 转换所有不匹配的动作
python /path/to/convert_motion_v11.py tiktok       # 只转换一个
```

每个动作旁边会生成 `<名字>_v11.convert.json`，记录去掉的 body、根高度修正和被关节限位截断的帧数。转换后在训练页的动作列表里选 `*_v11` 即可。实测 11 个动作转换后 `--dry-run` 全部通过；腿部、躯干、脚底点与原文件逐帧一致（误差 0），肘部位置差约 7 mm（夹爪被去掉），少量超出 v1.1 关节限位的帧会被截断到限位内。

## 删除结果

![回收站](docs/images/trash.png)

结果页每一行都有 🗑 按钮，训练页的任务卡片有「移除」按钮（只移走任务记录和日志，不动训练结果）。

- **远端的运行目录、checkpoint、policy 所在目录**：删除是两步。第一步移到远端回收站 `<workspace>/<console_dir>/trash`，只是改名，瞬间完成，在「结果 · 回收站」里可以恢复到原位置。第二步在回收站里「彻底删除」或「清空回收站」，这时才真正删除、释放磁盘，不能恢复。
- **只能删 `<repo>/rl/runs` 下面的内容**，而且必须是列表里出现过的路径；符号链接不删。
- **正在使用的内容会拒绝删除**：本后台正在跑的任务的运行目录，以及任何 python 进程（包括别人的训练 / 仿真）命令行里引用的、或打开着的 `rl/runs` 下的文件。
- **本机副本**（`data/results`、`data/renders`）直接删除，远端不受影响。

## 命令行自检

不开网页也可以检查连接和远端 agent：

```bash
docker exec mozi-train-console python -c "import config,json;from remote_host import Remote;print(json.dumps(Remote(config.load()).agent('status'),ensure_ascii=False)[:600])"
```

本机运行单元测试（不需要 ssh）：

```bash
python3 -m unittest discover -s tests -v
```

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| 顶部显示「连接失败：Permission denied (publickey)」 | 容器里没有可用的密钥。确认 `ssh <ssh_host> true` 在本机可用；密钥在 ssh-agent 里时要加上 `ssh-auth.sock` 那两行 |
| 「连接失败：… timed out」 | 容器到服务器的网络不通，例如 VPN / Tailscale 只在宿主机生效。先在宿主机 `ssh` 试，再检查 Docker Desktop 的网络设置 |
| 环境检查里 `mjlab` / `mujoco` 报错 | 远端 conda 环境没装完整，按 mozi_rl 文档重新运行 `tools/set_up.sh` |
| 任务状态是「中断（无退出码）」 | 进程没留下退出码就消失了（服务器重启或被 `kill -9`）。看日志末尾 |
| 回放失败：`No native simulation adapter` | walk 的旧格式 ONNX，先在「结果与导出」里从 `.pt` 导出 |
| SuperMimic 训练立即失败：`body name mismatch (extra=[...claw...])` | mozi_rl 自带的动作文件是按带夹爪（claw）的旧模型导出的，当前训练用的 v1.1 模型没有这 4 个 body。用下面「转换旧动作文件」一节的脚本生成 `*_v11` 版本再训练 |
| 训练曲线为空 | 训练还在编译 / 预热，或日志里还没有 reward 行；SuperMimic 会优先读运行目录下的 `metrics.jsonl` |

## 目录

```
server.py          HTTP 服务与路由（标准库 ThreadingHTTPServer）
console.py         业务：状态缓存、启动 / 停止 / 导出 / 渲染、拉取结果、本机回放列表
remote_host.py     唯一的 ssh 出口：调用 agent、上传脚本、tar 流式拉取
config.py          读取 config.toml
remote/agent.py           远端助手（只用标准库）
remote/render_rollout.py  远端无头渲染：video.mp4 + joints.json + io.f32（每步策略输入输出）
remote/inspect_policy.py  远端读取 ONNX：输入输出、网络层、观测布局（推理页用）
static/infer.js           推理页
tools/convert_motion_v11.py  把旧模型的 SuperMimic 动作文件转成 v1.1 可用的版本
static/            页面（原生 JS + CSS，无构建步骤）
tests/             单元测试
```

## 许可

MIT。mozi_rl 本身使用 GPL-3.0，本项目只通过命令行调用它，不包含它的代码。
