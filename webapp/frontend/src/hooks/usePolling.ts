import { useEffect, useRef } from 'react'

/** Calls `fn` immediately and then every `intervalMs`, until the component unmounts or
 * `enabled` becomes false. Used for job status/log polling instead of a websocket, which
 * is simple enough for a single local orchestrator UI. */
export function usePolling(fn: () => void, intervalMs: number, enabled = true) {
  const savedFn = useRef(fn)
  savedFn.current = fn

  useEffect(() => {
    if (!enabled) return
    savedFn.current()
    const id = setInterval(() => savedFn.current(), intervalMs)
    return () => clearInterval(id)
  }, [intervalMs, enabled])
}
