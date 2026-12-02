# Sourced by the field operator. P uses its pinned USB serial and checked APK.
camera_marker() {
  local raw
  raw=$("${A[@]}" shell cat "$SESS") || return 1
  raw=${raw%$'\r'}
  [[ $raw =~ ^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$ ]] || return 1
  printf '%s\n' "$raw"
}
start_camera() {
  "${P[@]}" camera-start --old "$old" --point "$point" --pin "$pin"
}
stop_camera() {
  if [[ ! -f $pin ]]; then
    # No input was attempted before this flag. Once pinned, never adopt another session.
    [[ -f ${pin%.sid}.requested ]] || return 0
    "${P[@]}" camera-bind --old "$old" --pin "$pin" || return 1
  fi
  sid=$(<"$pin")
  [[ $sid != "$old" ]] || return 1
  "${P[@]}" camera-stop --session "$sid" --point "$point" "$@"
}
