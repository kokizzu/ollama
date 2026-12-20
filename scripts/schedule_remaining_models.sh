#!/bin/sh
set -eu

ROOT=/home/kyz/go/src/ollama
UNIT=${OLLAMA_BENCH_TIMER_UNIT:-ollama-model-comparison-20261220}
WHEN=${OLLAMA_BENCH_SCHEDULE_AT:-'2026-12-20 03:00:00'}
MODEL_STORE=${OLLAMA_MODEL_STORE:-/mnt/team512/.ollama/models}
MODELS=${OLLAMA_BENCH_MODELS:-qwen3:1.7b,qwen3:30b,qwen3.5:4b-mtp-q4_K_M,qwen3.5:9b-q4_K_M,mimo-v2.6:9b-q4_K_M,gemma4:e4b-it-qat}
VARIANTS=${OLLAMA_BENCH_VARIANTS:-upstream-default,fork-automatic}
REPEATS=${OLLAMA_BENCH_REPEATS:-3}
CONTEXT=${OLLAMA_BENCH_CONTEXT:-8192}
TIMER="${UNIT}.timer"

plan() {
	printf '%s\n' \
		"One-time user timer: ${TIMER}" \
		"Local time: ${WHEN} SGT (UTC+08:00)" \
		"Working directory: ${ROOT}" \
		"Command: /usr/bin/make --no-print-directory -s bench-run-remaining-models OLLAMA_MODEL_STORE=${MODEL_STORE} OLLAMA_BENCH_MODELS=${MODELS} OLLAMA_BENCH_VARIANTS=${VARIANTS} OLLAMA_BENCH_REPEATS=${REPEATS} OLLAMA_BENCH_CONTEXT=${CONTEXT}" \
		"Models: ${MODELS}" \
		"Variants: ${VARIANTS}; ${REPEATS} alternating repeats; ${CONTEXT}-token context" \
		"Model store: ${MODEL_STORE}; target pulls any missing explicit model tags before benchmarking" \
		"Cloud-only DeepSeek is excluded because it has no local model weights." \
		"The timer runs only in this user's systemd manager. It does not wake a suspended computer."
	printf '%s\n' \
		"Apply command: /usr/bin/systemd-run --user --on-calendar='${WHEN}' --unit=${UNIT} --description='Ollama full model comparison' --working-directory=${ROOT} /usr/bin/make --no-print-directory -s bench-run-remaining-models OLLAMA_MODEL_STORE=${MODEL_STORE} OLLAMA_BENCH_MODELS=${MODELS} OLLAMA_BENCH_VARIANTS=${VARIANTS} OLLAMA_BENCH_REPEATS=${REPEATS} OLLAMA_BENCH_CONTEXT=${CONTEXT}"
}

apply() {
	load_state=$(/usr/bin/systemctl --user show "${TIMER}" --property=LoadState --value --no-pager)
	if [ "$load_state" = loaded ]; then
		printf 'Refusing to replace existing user timer %s\n' "$TIMER" >&2
		exit 1
	fi
	if [ "$load_state" != not-found ]; then
		printf 'Unexpected timer LoadState for %s: %s\n' "$TIMER" "$load_state" >&2
		exit 1
	fi
	exec /usr/bin/systemd-run --user --on-calendar="$WHEN" --unit="$UNIT" \
		--description='Ollama full model comparison' \
		--working-directory="$ROOT" \
		/usr/bin/make --no-print-directory -s bench-run-remaining-models \
		"OLLAMA_MODEL_STORE=$MODEL_STORE" \
		"OLLAMA_BENCH_MODELS=$MODELS" \
		"OLLAMA_BENCH_VARIANTS=$VARIANTS" \
		"OLLAMA_BENCH_REPEATS=$REPEATS" \
		"OLLAMA_BENCH_CONTEXT=$CONTEXT"
}

verify() {
	unit_state=$(/usr/bin/systemctl --user show "$TIMER" \
		--property=Id --property=LoadState --property=ActiveState \
		--property=NextElapseUSecRealtime --property=Triggers --no-pager)
	printf '%s\n' "$unit_state"
	case "$unit_state" in
		*'LoadState=loaded'*) ;;
		*) printf 'Timer %s is not loaded\n' "$TIMER" >&2; exit 1 ;;
	esac
	case "$unit_state" in
		*'ActiveState=active'*) ;;
		*) printf 'Timer %s is not active\n' "$TIMER" >&2; exit 1 ;;
	esac
	case "$unit_state" in
		*"NextElapseUSecRealtime="*"$WHEN"*) ;;
		*) printf 'Timer %s is not queued for the intended local time\n' "$TIMER" >&2; exit 1 ;;
	esac
}

diagnose() {
	printf 'Service state for %s.service:\n' "$UNIT"
	/usr/bin/systemctl --user show "${UNIT}.service" \
		--property=Id --property=LoadState --property=ActiveState --property=Result \
		--property=ExecMainCode --property=ExecMainStatus \
		--property=ExecMainStartTimestamp --property=ExecMainExitTimestamp --no-pager
	printf '\nUser journal for the scheduled window:\n'
	/usr/bin/journalctl --user --unit="${UNIT}.service" \
		--since='2026-12-20 02:55:00' --until='2026-12-20 10:00:00' \
		--no-pager --output=short-iso --lines=100
}

case "${1:-}" in
	plan) plan ;;
	apply) apply ;;
	verify) verify ;;
	diagnose) diagnose ;;
	*) printf 'usage: %s {plan|apply|verify|diagnose}\n' "$0" >&2; exit 2 ;;
esac
