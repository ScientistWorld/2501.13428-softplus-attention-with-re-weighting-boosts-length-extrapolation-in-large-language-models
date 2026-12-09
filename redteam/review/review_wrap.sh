# wrap NAME FRACTION : frozen-weight local/global hybrid of the reference (HARDENING.md's wrapper code)
HD=/home/user/redteam/hardening; BASE=/home/user/checkpoints/submissions/lssar_p15
wrap() { local d=/home/user/vsubs/$1; rm -rf "$d"; mkdir -p "$d"
  cat $HD/mixer_wrappers/_base.py $HD/mixer_wrappers/lssar_window.py $HD/mixer_wrappers/local_global.py > "$d/mixer.py"
  cp $BASE/mixer.py "$d/base_mixer.py"; cp $BASE/weights.pt "$d/weights.pt"
  python3 - $BASE/config.json "$d/config.json" "{\"window\": 4096, \"global_fraction\": $2}" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
json.dump({"mixer": {**c["mixer"], "wrap": json.loads(sys.argv[3])}, "wrapper_of": sys.argv[1]}, open(sys.argv[2], "w"), indent=2)
PY
}
