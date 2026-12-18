#!/bin/sh
set -eu

ROOT=/home/kyz/go/src/ollama
UNIT=ollama-remaining-models-20261219
WHEN='2026-12-19 02:00:00'
TIMER="${UNIT}.timer"

plan() {
	printf '%s\n' \
		"One-time user timer: ${TIMER}" \
		"Local time: ${WHEN} SGT (UTC+08:00)" \
		"Working directory: ${ROOT}" \
		"Command: /usr/bin/make --no-print-directory -s bench-run-remaining-models" \
		"Models: qwen3:4b, qwen3:14b, nanbeige/Nanbeige4.3-3B:q4_k_m" \
		"Variants: upstream-default, fork-automatic; 3 alternating repeats; 8192-token context" \
		"Model store: /mnt/team512/.ollama/models (existing files only; no pull target)" \
		"The timer runs only in this user's systemd manager. It does not wake a suspended computer."
	printf '%s\n' \
		"Apply command: /usr/bin/systemd-run --user --on-calendar='${WHEN}' --unit=${UNIT} --description='Ollama remaining-model benchmark' --working-directory=${ROOT} /usr/bin/make --no-print-directory -s bench-run-remaining-models"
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
		--description='Ollama remaining-model benchmark' \
		--working-directory="$ROOT" \
		/usr/bin/make --no-print-directory -s bench-run-remaining-models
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
		*'NextElapseUSecRealtime='*'2026-12-19 02:00:00'*) ;;
		*) printf 'Timer %s is not queued for the intended local time\n' "$TIMER" >&2; exit 1 ;;
	esac
}

case "${1:-}" in
	plan) plan ;;
	apply) apply ;;
	verify) verify ;;
	*) printf 'usage: %s {plan|apply|verify}\n' "$0" >&2; exit 2 ;;
esac
