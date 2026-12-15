#!/bin/bash
# 使い方: scripts/relocate.sh /新しい/k1_balance_jump のパス   （コード・設定内の絶対パスを書き換える）
OLD=/workspace/k1-mp-ecowalk-public/k1_balance_jump; NEW=$(realpath -m "$1"); ROOT=$(cd "$(dirname "$0")/.." && pwd)
grep -rIl --exclude-dir=.git --exclude-dir=res "$OLD" "$ROOT" | xargs sed -i "s#$OLD#$NEW#g"
echo "paths rewritten: $OLD -> $NEW  (リポジトリ全体の場所も変えた場合は k1_mp_gait56_ankle_spring の絶対パス /workspace/k1-mp-ecowalk-public も sed してください)"
