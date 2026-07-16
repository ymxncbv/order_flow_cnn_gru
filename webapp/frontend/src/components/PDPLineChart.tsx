import { useEffect, useRef } from 'react'

const WIDTH = 480
const HEIGHT = 180
const PAD = 32

interface Series {
  name: string
  color: string
  values: number[]
}

export default function PDPLineChart({ gridValues, series }: { gridValues: number[]; series: Series[] }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || gridValues.length === 0) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, WIDTH, HEIGHT)

    const allValues = series.flatMap((s) => s.values)
    const minY = Math.min(0, ...allValues)
    const maxY = Math.max(1, ...allValues)
    const range = maxY - minY || 1
    const x = (i: number) => PAD + (i / Math.max(1, gridValues.length - 1)) * (WIDTH - 2 * PAD)
    const y = (v: number) => HEIGHT - PAD - ((v - minY) / range) * (HEIGHT - 2 * PAD)

    ctx.strokeStyle = '#ccc'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(PAD, PAD)
    ctx.lineTo(PAD, HEIGHT - PAD)
    ctx.lineTo(WIDTH - PAD, HEIGHT - PAD)
    ctx.stroke()

    for (const s of series) {
      ctx.strokeStyle = s.color
      ctx.lineWidth = 2
      ctx.beginPath()
      s.values.forEach((v, i) => {
        const px = x(i), py = y(v)
        if (i === 0) ctx.moveTo(px, py)
        else ctx.lineTo(px, py)
      })
      ctx.stroke()
    }

    ctx.fillStyle = '#666'
    ctx.font = '10px sans-serif'
    ctx.fillText(minY.toFixed(2), 2, HEIGHT - PAD)
    ctx.fillText(maxY.toFixed(2), 2, PAD + 8)
    ctx.fillText(gridValues[0].toFixed(2), PAD, HEIGHT - 6)
    ctx.fillText(gridValues[gridValues.length - 1].toFixed(2), WIDTH - PAD - 30, HEIGHT - 6)
  }, [gridValues, series])

  if (gridValues.length === 0) return null

  return (
    <div>
      <canvas ref={canvasRef} width={WIDTH} height={HEIGHT} style={{ border: '1px solid var(--border)' }} />
      <div style={{ fontSize: 11, marginTop: 2 }}>
        {series.map((s) => (
          <span key={s.name} style={{ marginRight: 10 }}>
            <span style={{ color: s.color }}>&#9632;</span> {s.name}
          </span>
        ))}
      </div>
    </div>
  )
}
