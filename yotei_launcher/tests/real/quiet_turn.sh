# Runs one command in a fairlock turn, but only on a quiet PC. Never holds the lock while waiting.
busy() { tasklist | grep -iE '^(kyty_emulator|ninja|clang-cl)'; }
if [ "$1" = inner ]; then shift; busy && exit 75; "$@"; r=$?; echo "exit $r"; busy && echo "NOTE: a build or game started during the turn"; exit $r; fi
for i in $(seq 60); do
  if ! busy >/dev/null; then
    bash E:/Games/compressed/ghostofyoeti/game/research/night-2026-12-24/fairlock.sh "launcher: final build and test" bash "$0" inner "$@"; r=$?
    [ $r -ne 75 ] && exit $r
  fi
  sleep 60
done
echo "gave up after an hour: PC never quiet"; exit 75
