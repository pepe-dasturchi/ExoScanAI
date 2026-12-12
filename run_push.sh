#!/bin/sh
cd /d/exoAI/.tmp-sha256.xFsUcL || exit 1
git reset --hard a3b6ec3 || exit 1
exec git -c credential.helper="$PWD/gh-helper.sh" push origin main