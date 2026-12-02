#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail
REPO_URL="https://github.com/327542912/V71-Multimodal.git"
REPO_DIR="${V71_HOME:-$HOME/V71-Multimodal}"
BRANCH="v71-cognition-oneclick"
echo "=== V71 象数理阶段演化一键升级 ==="
command -v git >/dev/null || { echo "请先 pkg install git"; exit 1; }
command -v python >/dev/null || { echo "请先 pkg install python"; exit 1; }
command -v curl >/dev/null || { echo "请先 pkg install curl"; exit 1; }
if [ -d "$REPO_DIR/.git" ]; then
 cd "$REPO_DIR"
 stamp="$(date +%Y%m%d-%H%M%S)"; backup="$HOME/V71-backup-$stamp"; mkdir -p "$backup"
 git status --short > "$backup/git-status.txt" || true
 git diff > "$backup/local-changes.patch" || true
 git stash push --include-untracked -m "V71 auto-upgrade backup $stamp" || true
 [ ! -d v71_runs ] || cp -a v71_runs "$backup/"
 echo "本地状态和 v71_runs 已备份到 $backup"
 git fetch origin "$BRANCH"; git checkout -B "$BRANCH" "origin/$BRANCH"
else
 git clone --branch "$BRANCH" --depth 1 "$REPO_URL" "$REPO_DIR"; cd "$REPO_DIR"
fi
python -m pip install -e '.[dev]'
python -m compileall -q v71
python -m pytest -q
mkdir -p "$HOME/.config/v71"
cat > "$HOME/.config/v71/env.sh" <<'ENV'
export V71_LLM_ENDPOINT="http://127.0.0.1:8080/v1"
export V71_LLM_MODEL="local-model"
export V71_LEDGER="$HOME/V71-Multimodal/v71_runs/cognition_memory.json"
ENV
cat > "$HOME/v71-evolve" <<'LAUNCH'
#!/data/data/com.termux/files/usr/bin/bash
set -Eeuo pipefail
source "$HOME/.config/v71/env.sh"
cd "$HOME/V71-Multimodal"
if ! curl -fsS "${V71_LLM_ENDPOINT%/v1}/health" >/dev/null 2>&1; then
 echo "未检测到本地 llama-server，请先在另一个窗口启动服务。"; exit 2
fi
if [ "$#" -lt 1 ]; then echo '用法：v71-evolve "新证据或问题" [对象ID]'; exit 2; fi
python -m v71.cognition.cli --object "${2:-default-object}" --text "$1"
LAUNCH
chmod +x "$HOME/v71-evolve"
echo "升级完成。先启动 llama-server，再执行："
echo 'v71-evolve "第一次观察" object-001'
echo 'v71-evolve "追加新证据" object-001'
echo "阶段记忆：$REPO_DIR/v71_runs/cognition_memory.json"
