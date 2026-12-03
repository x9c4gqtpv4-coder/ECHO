#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ -x engine/ECHO ]; then
  ./engine/ECHO "$@"
  echo_status=$?
  printf '\n按回车关闭窗口。'; read -r echo_answer
  exit "$echo_status"
fi
for echo_python in python3.12 python3.11 python3; do
  if command -v "$echo_python" >/dev/null 2>&1 && "$echo_python" -c 'import sys; raise SystemExit(not ((3,11)<=sys.version_info[:2]<(3,13)))'; then
    "$echo_python" desktop/launch.py "$@"
    echo_status=$?
    if [ "$echo_status" -ne 0 ]; then printf '\n启动失败，请查看 START_HERE.md。按回车关闭。'; read -r echo_answer; fi
    exit "$echo_status"
  fi
done
printf '源码启动需要 Python 3.11 或 3.12。也可下载免安装的 Mac 终端包。按回车关闭。'
read -r echo_answer
exit 1
