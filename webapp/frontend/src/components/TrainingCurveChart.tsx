import { useEffect, useRef } from 'react'

export interface TrainingCurvePoint {
  epoch: number
  training_loss: number
  inner_calibration_loss: number
}

const WIDTH = 420
const HEIGHT = 160
const PAD = 28

export default function TrainingCurveChart({ history }: { history: TrainingCurvePoint[] }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || history.length === 0) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, WIDTH, HEIGHT)

    const allLoss = history.flatMap((h) => [h.training_loss, h.inner_calibration_loss])
    const minLoss = Math.min(...allLoss)
    const maxLoss = Math.max(...allLoss)
    const range = maxLoss - minLoss || 1

    const x = (epoch: number) =>
      PAD + ((epoch - history[0].epoch) / Math.max(1, history[history.length - 1].epoch - history[0].epoch)) * (WIDTH - 2 * PAD)
    const y = (loss: number) => HEIGHT - PAD - ((loss - minLoss) / range) * (HEIGHT - 2 * PAD)

    // axes
    ctx.strokeStyle = '#ccc'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(PAD, PAD)
    ctx.lineTo(PAD, HEIGHT - PAD)
    ctx.lineTo(WIDTH - PAD, HEIGHT - PAD)
    ctx.stroke()

    function drawLine(key: 'training_loss' | 'inner_calibration_loss', color: string) {
      ctx!.strokeStyle = color
      ctx!.lineWidth = 2
      ctx!.beginPath()
      history.forEach((h, i) => {
        const px = x(h.epoch)
        const py = y(h[key])
        if (i === 0) ctx!.moveTo(px, py)
        else ctx!.lineTo(px, py)
      })
      ctx!.stroke()
    }
    drawLine('training_loss', '#2a78d6')
    drawLine('inner_calibration_loss', '#c73534')

    ctx.fillStyle = '#666'
    ctx.font = '10px sans-serif'
    ctx.fillText(minLoss.toFixed(3), 2, HEIGHT - PAD)
    ctx.fillText(maxLoss.toFixed(3), 2, PAD + 8)
    ctx.fillText(`epoch ${history[0].epoch}`, PAD, HEIGHT - 6)
    ctx.fillText(`epoch ${history[history.length - 1].epoch}`, WIDTH - PAD - 40, HEIGHT - 6)
  }, [history])

  if (history.length === 0) return null

  return (
    <div>
      <canvas ref={canvasRef} width={WIDTH} height={HEIGHT} style={{ border: '1px solid var(--border)' }} />
      <div style={{ fontSize: 11, marginTop: 2 }}>
        <span style={{ color: '#2a78d6' }}>&#9632;</span> training_loss (fit) &nbsp;
        <span style={{ color: '#c73534' }}>&#9632;</span> inner_calibration_loss (early-stop signal)
      </div>
    </div>
  )
}
