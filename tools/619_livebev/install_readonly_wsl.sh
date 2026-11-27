#!/usr/bin/env bash
# Run on WSL. The second entry point is invoked on PC2 after staging the files.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if [[ ${1:-} != --on-pc2 ]]; then
    pc=unitree@192.168.123.164
    stage=$(ssh "$pc" 'umask 077; mktemp -d /tmp/619-livebev.XXXXXXXX')
    [[ $stage =~ ^/tmp/619-livebev\.[a-zA-Z0-9]+$ ]]
    scp "$here/livebev_pose.py" "$here/bridge.patch" "$here/install_readonly_wsl.sh" "$pc:$stage/"
    # Windows checkouts may have CRLF. Normalize only these staged text files.
    ssh -t "$pc" "cd '$stage' && sed -i 's/\r$//' install_readonly_wsl.sh livebev_pose.py bridge.patch && bash install_readonly_wsl.sh --on-pc2"
    exit
fi

c=g1-posnav-humble
lio=g1-fastlio-humble
repo=/workspace/RealWorldG1
launcher="$HOME/.local/share/619-linkup/start_619_linkup_v3_LF.sh"
export ALLOW_MOTION=0
sudo -v
if [[ -n $(sudo ss -Hltn 'sport = :8888') ]]; then
    echo '端口 8888 已被占用。请在客户端断开，并由现场人员确认空闲后停止原网桥，再重跑。'
    exit 1
fi
sudo docker start "$lio" "$c" >/dev/null
stage=$(sudo docker exec "$c" mktemp -d /tmp/619-livebev.XXXXXXXX)
for f in bridge.patch livebev_pose.py; do
    sudo docker cp "$here/$f" "$c:$stage/$f"
done

# Patch a private copy first. Keep the deployed file and do not overwrite other edits.
sudo docker exec -i "$c" bash -s -- "$repo" "$stage" <<'INSTALL'
set -euo pipefail
repo=$1
stage=$2
rel=posnav/bridge
cd "$stage"
mkdir -p "$rel"
cp -p "$repo/$rel/tcp_bridge.py" "$rel/"
# The field Python file has CRLF even inside the Linux container. Match the
# LF patch in staging, then restore the deployed file's original line endings.
newline=$(/usr/bin/python3 - "$rel/tcp_bridge.py" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
data = p.read_bytes()
crlf = data.count(b"\r\n")
if crlf and crlf == data.count(b"\n"):
    p.write_bytes(data.replace(b"\r\n", b"\n"))
    print("crlf")
else:
    print("original")
PY
)
if git -c core.autocrlf=false apply --check bridge.patch; then
    git -c core.autocrlf=false apply bridge.patch
elif git -c core.autocrlf=false apply -R --check bridge.patch; then
    echo '网桥补丁已存在。'
else
    echo '现场网桥版本与补丁不匹配，保留原文件。'
    exit 1
fi
grep -q 'elif kind == "livebev_initialize"' "$rel/tcp_bridge.py"
if [[ "$newline" == crlf ]]; then
    /usr/bin/python3 - "$rel/tcp_bridge.py" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
PY
fi
/usr/bin/python3 -m py_compile "$rel/tcp_bridge.py" livebev_pose.py
dest="$repo/$rel"
if [[ -e "$dest/livebev_pose.py" ]] && ! cmp -s livebev_pose.py "$dest/livebev_pose.py"; then
    echo '已有不同版本的定位扩展，请先比对。'
    exit 1
fi
if [[ ! -e "$dest/livebev_pose.py" ]]; then
    install -m 644 livebev_pose.py "$dest/livebev_pose.py"
fi
if ! cmp -s "$rel/tcp_bridge.py" "$dest/tcp_bridge.py"; then
    backup=$(mktemp "$dest/tcp_bridge.py.before-livebev.XXXXXXXX")
    cp -p "$dest/tcp_bridge.py" "$backup"
    tmp=$(mktemp "$dest/.tcp_bridge.XXXXXXXX")
    cp -p "$dest/tcp_bridge.py" "$tmp"
    cat "$rel/tcp_bridge.py" > "$tmp"
    mv "$tmp" "$dest/tcp_bridge.py"
    echo "原网桥备份：$backup"
fi
INSTALL

if sudo docker exec "$c" pgrep -f '[l]ive_bev_node[.]py' >/dev/null; then
    sudo docker exec "$lio" pgrep -x fastlio_mapping >/dev/null || {
        echo 'LiveBEV 已在运行，但未找到 FAST-LIO。请导航组检查定位进程。'
        exit 1
    }
    echo '沿用已运行的 FAST-LIO 和 LiveBEV。'
else
    test -r "$launcher" || { echo "找不到导航组启动脚本：$launcher"; exit 1; }
    ALLOW_MOTION=0 ONLY_BRIDGE=0 bash "$launcher"
fi
sudo docker exec "$c" pgrep -af '[l]ive_bev_node[.]py' >/dev/null
sudo docker exec "$lio" pgrep -ax fastlio_mapping
echo '现在启动只读网桥。看到 motion_enabled=False 后，请保留这个 WSL 窗口并切换到客户端。'
sudo docker exec -it -e ALLOW_MOTION=0 \
    -e G1_BRIDGE_CONFIG=/workspace/maps/619_go2base/runtime_live_bev.yaml \
    -e G1_BRIDGE_RUNTIME=/workspace/RealWorldG1/.cache/tcp_bridge \
    -e G1_BRIDGE_BIND=192.168.123.164 -e G1_BRIDGE_PORT=8888 \
    "$c" bash -lc 'source /opt/ros/humble/setup.bash && exec bash /workspace/RealWorldG1/posnav/deploy/run_tcp_bridge.sh'
