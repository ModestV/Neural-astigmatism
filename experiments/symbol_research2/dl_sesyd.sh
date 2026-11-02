#!/bin/bash
# SESYD: diagrams (электрические схемы) и floorplans, plain http, без логина
B=http://mathieu.delalandre.free.fr/projects/sesyd/symbols
cd "$1" || exit 1
for n in 01 02 03 04 05 06 07 08 09 10 models; do
  curl -L -C - --retry 5 -s -O $B/diagrams/diagrams21-$n.zip
  curl -L -C - --retry 5 -s -O $B/floorplans/floorplans16-$n.zip
done
echo DONE
