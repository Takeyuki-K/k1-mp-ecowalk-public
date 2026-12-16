for f in "$@"; do echo "$(basename $f .out) $(grep push $f | python3 -c "
import sys,json
for l in sys.stdin:
    d=json.loads(l[5:]); b=d['by_dir']; print(f\"{d['dv']}:{d['survived']}({b['front']}/{b['back']}/{b['left']}/{b['right']})\", end=' ')")"; done
