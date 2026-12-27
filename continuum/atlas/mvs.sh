#!/usr/bin/env bash
set -eu
for key in police-box-at-the-mansei-bridge haines-shoe-house coffee-pot-inn xidashen-fortress shangsha-urban-village gyeongju-tower kentucky-s-stonehenge sundial-in-singapore-botanic-gardens biff-cinema-center ali-pasha-bazaar;do
 [[ ! -f "$HOME/cube_relief_runs/heritage/$key/meta.json" ]] || continue
 for i in {1..15};do test -s ".cube-local/heritage/raw/$key.zip" && ! test -d ".cube-local/heritage/raw/$key.parts" && break;sleep 4;done
 test -f ".cube-local/heritage/raw/$key.zip" || continue
 bash heritage/gpu.sh "$key" --size 1088 --views 132 --samples 7 || echo "Check $key"
done
