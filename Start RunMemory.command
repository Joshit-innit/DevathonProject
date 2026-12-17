#!/bin/bash
# Double-click this file in Finder to start RunMemory. Close the Terminal window (or press Ctrl+C) to stop it.
cd "$(dirname "$0")"
bash run.sh
echo ""
read -n 1 -s -r -p "RunMemory stopped. Press any key to close this window."
