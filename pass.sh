#!/bin/sh
case "$1" in
  *Username*) echo "x-access-token" ;;
  *Password*) exec "/c/Program Files/GitHub CLI/gh.exe" auth token ;;
  *) echo "" ;;
esac