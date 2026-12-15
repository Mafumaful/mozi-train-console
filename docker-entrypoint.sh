#!/bin/sh
# The host's ~/.ssh is mounted read-only at /ssh-host. ssh insists on strict permissions and on owning its files,
# so copy it into the container's own ~/.ssh and make macOS-only options (UseKeychain, ...) harmless.
set -e
if [ -d /ssh-host ]; then
  rm -rf /root/.ssh && mkdir -p /root/.ssh && chmod 700 /root/.ssh
  cp -R /ssh-host/. /root/.ssh/ 2>/dev/null || true
  rm -rf /root/.ssh/agent /root/.ssh/*.sock 2>/dev/null || true
  find /root/.ssh -type f -exec chmod 600 {} +
  if [ -f /root/.ssh/config ]; then
    { echo "IgnoreUnknown UseKeychain"; cat /root/.ssh/config; } > /root/.ssh/config.new
    mv /root/.ssh/config.new /root/.ssh/config
  fi
fi
if [ ! -f "$CONSOLE_CONFIG" ]; then
  echo "缺少配置文件 $CONSOLE_CONFIG：在仓库目录执行 cp config.example.toml config.toml 并填写，再用 -v \$PWD/config.toml:/app/config.toml:ro 挂载" >&2
  exit 1
fi
exec "$@"
