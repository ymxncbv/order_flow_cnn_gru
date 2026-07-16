import { useEffect, useRef, useState } from 'react'

// Sequential blue ramp (light->dark), from the dataviz skill's reference palette.
const SEQUENTIAL_RAMP = [
  '#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec',
  '#5598e7', '#3987e5', '#2a78d6', '#256abf', '#1c5cab',
  '#184f95', '#104281', '#0d366b',
]
// Diverging blue<->red pair with neutral gray midpoint.
const DIVERGING_NEGATIVE = ['#0d366b', '#184f95', '#1c5cab', '#256abf', '#2a78d6', '#3987e5', '#6da7ec', '#9ec5f4', '#cde2fb']
const DIVERGING_MIDPOINT = '#f0efec'
const DIVERGING_POSITIVE = ['#f9d4d3', '#f3aeac', '#ec8582', '#e34948', '#c73534', '#a52625', '#821c1b']

function lerpColor(hexA: string, hexB: string, t: number): string {
  const a = parseInt(hexA.slice(1), 16)
  const b = parseInt(hexB.slice(1), 16)
  const ar = (a >> 16) & 255, ag = (a >> 8) & 255, ab = a & 255
  const br = (b >> 16) & 255, bg = (b >> 8) & 255, bb = b & 255
  const r = Math.round(ar + (br - ar) * t)
  const g = Math.round(ag + (bg - ag) * t)
  const bl = Math.round(ab + (bb - ab) * t)
  return `rgb(${r},${g},${bl})`
}

function sequentialColor(value: number, max: number): string {
  const t = Math.max(0, Math.min(1, max > 0 ? value / max : 0))
  const scaled = t * (SEQUENTIAL_RAMP.length - 1)
  const i = Math.floor(scaled)
  const frac = scaled - i
  if (i >= SEQUENTIAL_RAMP.length - 1) return SEQUENTIAL_RAMP[SEQUENTIAL_RAMP.length - 1]
  return lerpColor(SEQUENTIAL_RAMP[i], SEQUENTIAL_RAMP[i + 1], frac)
}

function divergingColor(value: number, maxAbs: number): string {
  if (maxAbs <= 0) return DIVERGING_MIDPOINT
  const t = Math.max(-1, Math.min(1, value / maxAbs))
  if (Math.abs(t) < 0.02) return DIVERGING_MIDPOINT
  const ramp = t > 0 ? DIVERGING_POSITIVE : DIVERGING_NEGATIVE.slice().reverse()
  const at = Math.abs(t)
  const scaled = at * (ramp.length - 1)
  const i = Math.floor(scaled)
  const frac = scaled - i
  if (i >= ramp.length - 1) return ramp[ramp.length - 1]
  return lerpColor(i === 0 ? DIVERGING_MIDPOINT : ramp[i], ramp[i + 1], i === 0 ? scaled : frac)
}

function percentile(values: number[], p: number): number {
  const sorted = values.slice().sort((a, b) => a - b)
  const idx = Math.floor(sorted.length * p)
  return sorted[Math.min(idx, sorted.length - 1)] ?? 0
}

export default function FootprintHeatmap({
  data,
  channel,
}: {
  data: { candle_start_ms: number[]; volume_shape: number[][]; delta_shape: number[][]; number_of_bins: number }
  channel: 'volume' | 'delta'
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null)

  const grid = channel === 'volume' ? data.volume_shape : data.delta_shape
  const nCandles = grid.length
  const nBins = data.number_of_bins
  const cellW = Math.max(1, Math.floor(900 / nCandles))
  const cellH = 6
  const width = cellW * nCandles
  const height = cellH * nBins

  const flat = grid.flat()
  const scaleMax = channel === 'volume' ? percentile(flat, 0.98) : percentile(flat.map(Math.abs), 0.98)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, width, height)
    for (let c = 0; c < nCandles; c++) {
      for (let b = 0; b < nBins; b++) {
        const value = grid[c][b]
        ctx.fillStyle = channel === 'volume' ? sequentialColor(value, scaleMax) : divergingColor(value, scaleMax)
        // bin 0 = lowest price (bottom), so flip vertically for a natural price-axis look
        ctx.fillRect(c * cellW, (nBins - 1 - b) * cellH, cellW, cellH)
      }
    }
  }, [grid, nCandles, nBins, cellW, cellH, channel, scaleMax, width, height])

  function onMouseMove(e: React.MouseEvent<HTMLCanvasElement>) {
    const rect = e.currentTarget.getBoundingClientRect()
    const x = e.clientX - rect.left
    const y = e.clientY - rect.top
    const c = Math.min(nCandles - 1, Math.max(0, Math.floor(x / cellW)))
    const b = Math.min(nBins - 1, Math.max(0, nBins - 1 - Math.floor(y / cellH)))
    const value = grid[c]?.[b]
    if (value === undefined) {
      setHover(null)
      return
    }
    const time = new Date(data.candle_start_ms[c]).toISOString()
    setHover({ x, y, text: `${time}  bin=${b}  value=${value.toFixed(4)}` })
  }

  return (
    <div style={{ position: 'relative', overflowX: 'auto' }}>
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        style={{ imageRendering: 'pixelated', border: '1px solid var(--border)' }}
        onMouseMove={onMouseMove}
        onMouseLeave={() => setHover(null)}
      />
      {hover && (
        <div
          style={{
            position: 'absolute', left: hover.x + 12, top: hover.y, pointerEvents: 'none',
            background: '#111', color: '#fff', fontSize: 11, padding: '3px 6px', borderRadius: 4,
            whiteSpace: 'nowrap', zIndex: 10,
          }}
        >
          {hover.text}
        </div>
      )}
      <div style={{ fontSize: 11, opacity: 0.6, marginTop: 4 }}>
        {channel === 'volume'
          ? `sequential scale, 0 -> ${scaleMax.toFixed(4)} (98th pct); bin 0 at bottom (candle open at center)`
          : `diverging scale, +-${scaleMax.toFixed(4)} (98th pct of |value|); blue=sell-dominant, red=buy-dominant`}
      </div>
    </div>
  )
}
