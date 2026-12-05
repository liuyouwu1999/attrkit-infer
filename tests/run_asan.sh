#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! pkg-config --exists opencv4; then
    echo "[ERR] 缺 OpenCV4 开发库: brew install opencv 后重试" >&2
    exit 2
fi
clang++ -std=c++17 -fsanitize=address -g -Istubs test_tensor_asan.cpp -o test_asan $(pkg-config --cflags --libs opencv4)
./test_asan
