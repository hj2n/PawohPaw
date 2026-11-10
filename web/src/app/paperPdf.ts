/**
 * 화면에 보이는 보고서 종이를 그대로 PDF 로 만든다(웹·앱 공용 방식, frontend/src/app/paperPdf.ts 와 같은 코드).
 * 종이 요소를 그림으로 떠서 A4 폭에 맞추고, 쪽 경계는 종이 안 블록 사이에서 자른다(블록이 쪽 높이보다 크면 그 안에서 자른다).
 */
import { toCanvas } from 'html-to-image'
import { jsPDF } from 'jspdf'

const A4_W = 210
const A4_H = 297
const MARGIN = 10 // mm, 쪽 위아래·좌우 여백

/** 종이 안에서 자를 수 있는 높이(px, 종이 위 기준)와 깊이. 깊이 0 = 종이 바로 아래 블록(절) 사이 */
function cutPoints(paper: HTMLElement): { y: number; depth: number }[] {
  const top = paper.getBoundingClientRect().top
  const out = new Map<number, number>()
  const walk = (el: Element, depth: number) => {
    for (const c of Array.from(el.children)) {
      const r = c.getBoundingClientRect()
      if (r.height <= 0) continue
      const y = Math.round(r.bottom - top)
      out.set(y, Math.min(out.get(y) ?? 9, depth))
      // 큰 블록(표·카드 묶음)은 한 단계씩 더 들어가 줄 단위로도 자를 수 있게
      if (depth < 8 && r.height > 40) walk(c, depth + 1)
    }
  }
  walk(paper, 0)
  // 그림(몸 그림·그래프)이 든 블록은 가운데서 자르지 않는다: 그림을 감싼 블록의 위~아래 사이 경계는 버린다
  const page = paper.getBoundingClientRect().width * ((A4_H - MARGIN * 2) / (A4_W - MARGIN * 2))
  const keep: [number, number][] = []
  for (const g of Array.from(paper.querySelectorAll('svg, img, canvas'))) {
    const box = (g.parentElement && g.parentElement !== paper ? g.parentElement : g).getBoundingClientRect()
    if (box.height > 0 && box.height < page * 0.9) keep.push([box.top - top, box.bottom - top])
  }
  return [...out]
    .map(([y, depth]) => ({ y, depth }))
    .filter((c) => !keep.some(([a, b]) => c.y > a + 1 && c.y < b - 1))
    .sort((a, b) => a.y - b.y)
}

/** 쪽 끝(end) 위에서 자를 곳: 절 사이를 먼저 고르고, 쪽이 너무 비면 더 안쪽 경계로 */
function pickCut(cuts: { y: number; depth: number }[], y: number, end: number, page: number): number {
  for (const [depth, fill] of [[0, 0.6], [1, 0.7], [2, 0.75], [8, 0.3]] as const) {
    const ok = cuts.filter((c) => c.depth <= depth && c.y > y + page * fill && c.y <= end)
    if (ok.length) return ok[ok.length - 1].y
  }
  return end
}

export async function paperToPdf(paper: HTMLElement): Promise<Blob> {
  if (document.fonts?.ready) await document.fonts.ready
  const scale = 2
  const canvas = await toCanvas(paper, { pixelRatio: scale, backgroundColor: '#ffffff', cacheBust: true })
  const cssW = paper.getBoundingClientRect().width
  const contentW = A4_W - MARGIN * 2
  const mmPerPx = contentW / cssW
  const pageCss = (A4_H - MARGIN * 2) / mmPerPx // 한 쪽에 들어가는 CSS px 높이
  const totalCss = canvas.height / scale
  const cuts = cutPoints(paper)

  const pdf = new jsPDF({ unit: 'mm', format: 'a4', orientation: 'portrait', compress: true })
  let y = 0
  let first = true
  while (y < totalCss - 1) {
    let end = Math.min(totalCss, y + pageCss)
    if (end < totalCss) {
      end = pickCut(cuts, y, end, pageCss)
    }
    const h = end - y
    const slice = document.createElement('canvas')
    slice.width = canvas.width
    slice.height = Math.ceil(h * scale)
    const ctx = slice.getContext('2d')!
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, slice.width, slice.height)
    ctx.drawImage(canvas, 0, Math.round(y * scale), canvas.width, slice.height, 0, 0, canvas.width, slice.height)
    if (!first) pdf.addPage()
    first = false
    pdf.addImage(slice.toDataURL('image/jpeg', 0.92), 'JPEG', MARGIN, MARGIN, contentW, h * mmPerPx)
    y = end
  }
  return pdf.output('blob')
}

/** 브라우저: 파일로 내려받기 */
export function downloadBlob(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${fileName.replace(/[\/:*?"<>|]/g, '_').trim() || 'report'}.pdf`
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}
