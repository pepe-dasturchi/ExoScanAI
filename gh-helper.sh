#!/bin/sh
if [ "$1" = "get" ]; then
  echo "username=pepe-dasturchi"
  echo "password=$("/c/Program Files/GitHub CLI/gh.exe" auth token)"
fi
