import { useEffect, useRef } from 'react'

const WIDTH = 480
const HEIGHT = 180
const PAD = 32

export default function EquityCurveChart({ equity, drawdownBps }: { equity: number[]; drawdownBps: number[] }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || equity.length === 0) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, WIDTH, HEIGHT)

    const minEq = Math.min(...equity)
    const maxEq = Math.max(...equity)
    const range = maxEq - minEq || 1
    const x = (i: number) => PAD + (i / Math.max(1, equity.length - 1)) * (WIDTH - 2 * PAD)
    const yEq = (v: number) => HEIGHT - PAD - ((v - minEq) / range) * (HEIGHT - 2 * PAD)

    ctx.strokeStyle = '#ccc'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(PAD, PAD)
    ctx.lineTo(PAD, HEIGHT - PAD)
    ctx.lineTo(WIDTH - PAD, HEIGHT - PAD)
    ctx.stroke()

    ctx.strokeStyle = '#2a78d6'
    ctx.lineWidth = 2
    ctx.beginPath()
    equity.forEach((v, i) => {
      const px = x(i), py = yEq(v)
      if (i === 0) ctx.moveTo(px, py)
      else ctx.lineTo(px, py)
    })
    ctx.stroke()

    ctx.fillStyle = '#666'
    ctx.font = '10px sans-serif'
    ctx.fillText(minEq.toFixed(3), 2, HEIGHT - PAD)
    ctx.fillText(maxEq.toFixed(3), 2, PAD + 8)
    ctx.fillText(`trade 1`, PAD, HEIGHT - 6)
    ctx.fillText(`trade ${equity.length}`, WIDTH - PAD - 50, HEIGHT - 6)

    if (drawdownBps.length === equity.length) {
      // Shaded band below the baseline, scaled so the worst drawdown reaches 40% of the
      // chart height - a separate, smaller-scale visual cue alongside the equity curve.
      const minDd = Math.min(...drawdownBps, 0)
      const ddRange = -minDd || 1
      const bandHeight = (HEIGHT - 2 * PAD) * 0.4
      ctx.fillStyle = 'rgba(199, 53, 52, 0.25)'
      ctx.beginPath()
      ctx.moveTo(x(0), HEIGHT - PAD)
      drawdownBps.forEach((v, i) => {
        const py = HEIGHT - PAD - (-v / ddRange) * bandHeight
        ctx.lineTo(x(i), py)
      })
      ctx.lineTo(x(drawdownBps.length - 1), HEIGHT - PAD)
      ctx.closePath()
      ctx.fill()
    }
  }, [equity, drawdownBps])

  if (equity.length === 0) return <p style={{ fontSize: 12, opacity: 0.6 }}>No trades in this scenario.</p>

  return (
    <div>
      <canvas ref={canvasRef} width={WIDTH} height={HEIGHT} style={{ border: '1px solid var(--border)' }} />
      <div style={{ fontSize: 11, marginTop: 2 }}>
        <span style={{ color: '#2a78d6' }}>&#9632;</span> equity (constant notional) &nbsp;
        <span style={{ color: 'rgba(199,53,52,0.6)' }}>&#9632;</span> drawdown (shaded)
      </div>
    </div>
  )
}
