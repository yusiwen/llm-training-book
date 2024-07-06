#!/usr/bin/env bash
# Build both editions into book/{en,zh}, then write the landing page.
#
# English is the base book.toml; Chinese is the same source tree with the title,
# description, language and src overridden through MDBOOK_BOOK__* (mdBook has no
# --config flag, and two book.toml files would drift). The {{num:key}} markers are
# expanded into a staging copy of each tree first, so mdBook never sees a marker and
# the sources stay the single truth.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
MD=scripts/md.sh
STAGE=book.staging
BASE="${SITE_BASE:-}"
BUILD_LOG=tmp/build.log
mkdir -p tmp
: > "$BUILD_LOG"

if ! "$PY" scripts/expand-numbers.py --quiet >> "$BUILD_LOG" 2>&1; then
  echo "build: expand-numbers failed; see $BUILD_LOG" >&2
  tail -20 "$BUILD_LOG" >&2
  exit 1
fi

rm -rf "$STAGE"
mkdir -p "$STAGE"

if ! MDBOOK_BOOK__SRC="tmp/src-en" \
   MDBOOK_OUTPUT__HTML__SITE_URL="$BASE/en/" \
     "$MD" build --dest-dir "$STAGE/en" >> "$BUILD_LOG" 2>&1; then
  echo "build: the en edition failed; last 30 lines of $BUILD_LOG:" >&2
  tail -30 "$BUILD_LOG" >&2
  exit 1
fi

if ! MDBOOK_BOOK__SRC="tmp/src-zh" \
   MDBOOK_BOOK__TITLE="从零训练一个小语言模型：损失、数据与后训练" \
   MDBOOK_BOOK__DESCRIPTION="用 260K 到 11M 参数的小模型，把损失、优化器、数据与后训练一步步算出来" \
   MDBOOK_BOOK__LANGUAGE="zh-CN" \
   MDBOOK_OUTPUT__HTML__SITE_URL="$BASE/zh/" \
     "$MD" build --dest-dir "$STAGE/zh" >> "$BUILD_LOG" 2>&1; then
  echo "build: the zh edition failed; last 30 lines of $BUILD_LOG:" >&2
  tail -30 "$BUILD_LOG" >&2
  exit 1
fi

mkdir -p book
rm -rf book/en book/zh
mv "$STAGE/en" book/en
mv "$STAGE/zh" book/zh
rm -rf "$STAGE"
"$PY" scripts/sync-assets.py --quiet

echo "built: book/en (English) and book/zh (中文)"
