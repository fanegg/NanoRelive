import {Preview, unpack} from './webgpu.js'

const $ = id => document.getElementById(id)
const canvas = $('screen'), ctx = canvas.getContext('2d', {alpha:false})
const hold = $('hold'), same = $('same'), pair = $('pair')
const keys = new Set(), held = new Set()
let session, media, srcURL, drag, display = 'refined', serial = 0, pending
const status = s => { $('status').textContent = s }
const attempt = fn => async (...args) => {
  try { await fn(...args) }
  catch (e) { if (e.name !== 'AbortError') status(e.message) }
}
async function request(path, body, signal) {
  const res = await fetch(path, {method:'POST', headers:{'X-Viewer':'1'}, body, signal})
  if (!res.ok) throw Error(res.status === 409 ? 'Open the scene again.' : 'Request failed. Check the viewer terminal.')
  return res
}

// Length-prefixed packets let the first refined block play while later blocks arrive.
async function* packets(res) {
  const reader = res.body.getReader()
  let buffer = new Uint8Array(0), used = 0, size = 0
  for (;;) {
    const {value, done} = await reader.read()
    if (done) break
    let pos = 0
    while (pos < value.length) {
      if (!buffer.length) buffer = new Uint8Array(size || 4)
      const n = Math.min(buffer.length - used, value.length - pos)
      buffer.set(value.subarray(pos, pos+n), used)
      used += n
      pos += n
      if (used !== buffer.length) continue
      if (size) {
        yield buffer.buffer
        size = 0
      } else {
        size = new DataView(buffer.buffer).getUint32(0, true)
        if (!size) return
      }
      buffer = new Uint8Array(0)
      used = 0
    }
  }
  if (used || size) throw Error('Connection interrupted. Reconnect to continue.')
}

const json = bytes => JSON.parse(new TextDecoder().decode(bytes))
const clearResults = s => {
  for (const pic of s.pics) pic?.close()
  s.pics = []
  s.revision = s.shown = null
  same.disabled = $('save').disabled = true
}
function closeScene() {
  ++serial
  pending?.abort()
  if (session) {
    session.driver.close()
    clearResults(session)
    clearTimeout(session.timer)
  }
  session = null
  releaseInputs()
  pair.close()
  hold.disabled = true
  $('tools').disabled = $('time').disabled = $('play').disabled = true
  $('clock').textContent = ''
  $('crop').hidden = true
  $('record').textContent = 'Record'
  $('record').ariaPressed = $('anchor').ariaPressed = 'false'
  $('start').value = 0
  $('shift').value = 50
  if (srcURL) URL.revokeObjectURL(srcURL)
  srcURL = media = drag = null
}

function drawCrop() {
  const w = media.videoWidth || media.naturalWidth, h = media.videoHeight || media.naturalHeight
  const k = Math.max(832/w, 480/h), t = +$('shift').value / 100
  ctx.fillStyle = 'black'
  ctx.fillRect(0, 0, 832, 480)
  ctx.drawImage(media, (w-832/k)*t, (h-480/k)*t, 832/k, 480/k, 0, 0, 832, 480)
  $('seconds').value = (+$('start').value).toFixed(2) + ' s'
}

function waitFor(element, event) {
  return new Promise((resolve, reject) => {
    const done = () => {
      element.removeEventListener(event, done)
      element.removeEventListener('error', failed)
      resolve()
    }
    function failed() {
      reject(Error('Could not decode this file.'))
      done()
    }
    element.addEventListener(event, done)
    element.addEventListener('error', failed)
  })
}

async function choose(file, example=false) {
  closeScene()
  const id = serial
  if (example) {
    status('Opening Two cats…')
    pending = new AbortController()
    file = await (await fetch('/example.mp4', {signal:pending.signal})).blob()
    if (id !== serial) return
  }
  if (!file || file.size > 32*1024*1024 || !/^(image\/(png|jpeg|webp)|video\/(mp4|webm))$/.test(file.type))
    throw Error('Choose a JPG, PNG, WebP, MP4 or WebM up to 32 MB.')
  const video = file.type.startsWith('video')
  media = video ? document.createElement('video') : new Image()
  const ready = waitFor(media, video ? 'loadeddata' : 'load')
  media.src = srcURL = URL.createObjectURL(file)
  await ready
  if (id !== serial) return
  if (video && !(media.duration >= .75 && media.duration <= 120)) throw Error('Use 0.75 to 120 seconds of video.')
  canvas.width = 832
  canvas.height = 480
  $('crop').hidden = false
  $('clip').hidden = !video || media.duration < 1.75
  $('begin').hidden = !video
  $('span').value = video && media.duration >= 1.75 ? '21' : '9'
  if (video) {
    $('start').max = Math.max(0, media.duration - +$('span').value / 12)
    const seek = waitFor(media, 'seeked')
    media.currentTime = .1 / 12
    await seek
    if (serial !== id) return
    media.onseeked = () => { if (serial === id) drawCrop() }
  }
  if (example) return build()
  $('build').disabled = false
  drawCrop()
  status(video ? 'Choose a clip at 12 fps, then build the scene.' : 'Adjust the crop, then build the scene.')
}

async function build() {
  const el = media, id = serial, count = el.videoWidth ? +$('span').value : 1
  const raw = new Uint8Array(832 * 480 * 3 * count)
  $('build').disabled = true
  const start = +$('start').value
  for (let i=0, j=0; i<count; i++) {
    if (count > 1) {
      if (el.seeking) await waitFor(el, 'seeked')
      const ready = waitFor(el, 'seeked')
      el.currentTime = start + (i + .1) / 12
      await ready
    }
    if (serial !== id) return
    drawCrop()
    const src = ctx.getImageData(0,0,832,480).data
    for (let p=0; p<src.length; p+=4) {
      raw[j++] = src[p]
      raw[j++] = src[p+1]
      raw[j++] = src[p+2]
    }
  }
  await openScene(raw)
}

function sourceFrames(data, width, height) {
  const src = new Uint8Array(data), result = []
  for (let i=0; i<src.length;) {
    const photo = document.createElement('canvas')
    photo.width = width
    photo.height = height
    const pixels = new ImageData(width, height)
    for (let j=0; j<pixels.data.length; j+=4) {
      pixels.data[j] = src[i++]
      pixels.data[j+1] = src[i++]
      pixels.data[j+2] = src[i++]
      pixels.data[j+3] = 255
    }
    photo.getContext('2d').putImageData(pixels, 0, 0)
    result.push(photo)
  }
  return result
}

async function openScene(body, reconnect=false) {
  closeScene()
  const id = serial
  pending = new AbortController()
  status(reconnect ? 'Reconnecting…' : 'Reconstructing scene…')
  const stream = packets(await request(reconnect ? '/reconnect' : '/open', body, pending.signal))
  const meta = json((await stream.next()).value)
  if (id !== serial) return
  const surface = document.createElement('canvas')
  canvas.width = surface.width = meta.size[1]
  canvas.height = surface.height = meta.size[0]
  const driver = new Preview(surface)
  const init = driver.init(Math.max(...meta.clouds.map(c => c.n)))
  const clouds = []
  try {
    for (const info of meta.clouds) clouds.push(unpack((await stream.next()).value, info))
    const photos = sourceFrames((await stream.next()).value, canvas.width, canvas.height)
    await init
    if (id !== serial) return driver.close()
    session = {driver, meta, clouds, photos, pics:[], prev:performance.now(), seq:0}
    $('object').hidden = !meta.clouds[0].selected
    $('tools').disabled = false
    reset()
    const active = session
    requestAnimationFrame(t => loop(t, active))
  } catch (e) {
    driver.close()
    throw e
  }
}

function controls(s) {
  const n = s.take?.length || s.meta.frames.length
  $('time').max = n-1
  $('play').disabled = $('time').disabled = n < 2
  $('play').textContent = s.playing ? 'Pause' : 'Play'
  $('anchor').ariaPressed = String(!!s.anchor)
  hold.disabled = !!s.recording
  $('record').ariaPressed = String(!!s.recording)
  $('record').textContent = s.recording ? 'Finish' : 'Record'
}

function reset() {
  releaseInputs()
  const s = session
  s.playing = s.meta.frames.length > 1
  s.index = s.anchor = 0
  s.pose = [0,0,0,0,0]
  s.take = s.recording = null
  for (const id of ['x','y','z','turn']) $(id).value = 0
  $('speed').value = 1
  controls(s)
  change()
}

function sample(s) {
  const values = [...s.pose, +$('x').value, -$('y').value, +$('z').value]
  const half = +$('turn').value * Math.PI / 360
  if (s.anchor || half) values.push(s.anchor)
  if (half) values.push(Math.cos(half), 0, Math.sin(half), 0)
  return values
}

function change() {
  const s = session
  if (s.take) {
    s.index = s.take[Math.floor(s.index)].frame
    s.take = null
    controls(s)
  }
  s.seq = (s.seq || 0) + 1
  clearResults(s)
  clearTimeout(s.timer)
  if (!s.recording) {
    status('WebGPU preview')
    if ($('auto').checked) s.timer = setTimeout(attempt(refine), 105)
  }
}

async function refine() {
  const s = session
  if (!s || s.recording) return
  clearTimeout(s.timer)
  if (s.busy) { s.queued = true; return }
  s.busy = true
  const version = s.meta.version, seq = s.seq
  const plan = s.take || s.meta.frames.map((_,frame) => ({frame, sample:sample(s)}))
  status('Refining…')
  clearResults(s)
  try {
    const response = await request('/refine', JSON.stringify({version, plan}), pending.signal)
    const stream = packets(response)
    const {revision} = json((await stream.next()).value)
    let i = 0
    for await (const bytes of stream) {
      if (s !== session || s.seq !== seq) return
      const pic = await createImageBitmap(new Blob([bytes], {type:'image/jpeg'}))
      if (s !== session || s.seq !== seq) { pic.close(); return }
      s.pics[i++] = pic
      status('Refining ' + i + ' / ' + plan.length)
    }
    if (s !== session || s.seq !== seq) return
    if (i !== plan.length) throw Error('Incomplete replay. Refine again.')
    s.revision = revision
    $('save').disabled = false
    status('Refined · ' + i + (i === 1 ? ' frame' : ' frames'))
  } finally {
    s.busy = false
    if (session === s && s.queued) {
      s.queued = false
      if (!s.recording) s.timer = setTimeout(attempt(refine), 0)
    }
  }
}

function move(s, dt) {
  const axis = (a,b) => Number(keys.has(a)) - Number(keys.has(b))
  const delta = [axis('KeyD','KeyA'),axis('KeyE','KeyQ'),axis('KeyW','KeyS'),
                 axis('ArrowRight','ArrowLeft'),axis('ArrowUp','ArrowDown')]
  if (delta.some(Boolean)) {
    delta.forEach((v,j) => s.pose[j] += v*dt*(j<3 ? 1.12 : .9))
    change()
  }
}

function layer(s, row, values) {
  const cloud = s.clouds[row.source], info = s.meta.clouds[row.source]
  if (!info.selected || !values[11]) return cloud
  const a = 2 * Math.atan2(values[11],values[9])
  if (s.rotation?.a === a) return s.rotation
  const pos = cloud.pos.slice(), c = Math.cos(a), sn = Math.sin(a)
  const [x,,z] = info.pivot
  for (let i=(cloud.n-info.selected)*4; i<pos.length; i+=4) {
    const dx = pos[i]-x, dz = pos[i+2]-z
    pos[i] = x + c*dx + sn*dz
    pos[i+2] = z - sn*dx + c*dz
  }
  return s.rotation = {...cloud, pos, a}
}

function gaussian(s, row, values) {
  s.driver.draw(layer(s,row,values), s.meta,row,values)
  return s.driver.canvas
}

function draw(s, index, frame, values) {
  const row = s.meta.frames[frame], pic = s.pics[index]
  const w = canvas.width, h = canvas.height
  const mode = s.recording || held.size ? 'preview' : display
  if (mode === 'source') ctx.drawImage(s.photos[row.source],0,0)
  else if (pic && mode === 'refined') ctx.drawImage(pic,0,0)
  else {
    ctx.drawImage(gaussian(s,row,values),0,0)
    if (mode === 'compare' && pic) {
      ctx.drawImage(pic,w/2,0,w/2,h,w/2,0,w/2,h)
      ctx.fillStyle = 'white'
      ctx.fillRect(w/2,0,1,h)
    }
  }
  // A recording can revisit one source frame with several different camera poses.
  const ready = !!pic && (mode === 'refined' || mode === 'compare')
  if (ready !== !!s.shown) same.disabled = !ready
  s.shown = ready ? {index,row,values,pic} : null
  $('time').value = index
  $('clock').textContent = (index+1) + ' / ' + (+$('time').max+1)
}

same.onclick = attempt(() => {
  if (!session?.shown || held.size) return
  const {index,row,values,pic} = session.shown
  function copy(target, image) {
    target.width = canvas.width
    target.height = canvas.height
    target.getContext('2d').drawImage(image,0,0)
  }
  copy($('pairGS'), gaussian(session,row,values))
  copy($('pairRefined'), pic)
  $('pairTitle').textContent = 'Same frame · ' + (index+1)
  releaseInputs()
  pair.showModal()
})

function loop(t, s) {
  if (s !== session || !s) return
  const dt = Math.max(0, Math.min(.1,(t-s.prev)/1000))
  s.prev = t
  if (pair.open) return requestAnimationFrame(next)
  move(s,dt)
  const n = s.take?.length || s.meta.frames.length
  if (s.playing) s.index = ((s.index + dt*s.meta.fps*+$('speed').value) % n + n) % n
  const i = Math.floor(s.index), row = s.take?.[i]
  const values = row?.sample || sample(s)
  if (s.recording && t >= s.next) {
    s.recording.push({frame:i, sample:values})
    s.next += 1000/s.meta.fps
    status('Recording · ' + s.recording.length + ' frames')
    if (s.recording.length === 1440) return $('record').click(), requestAnimationFrame(next)
  }
  try { draw(s,i,row?.frame ?? i,values) }
  catch (e) { status(e.message); return }
  function next(t) { loop(t,s) }
  requestAnimationFrame(next)
}

$('file').onchange = attempt(async e => {
  const file = e.target.files[0]
  e.target.value = ''
  if (file) await choose(file)
})
$('choose').onclick = () => $('file').click()
$('cats').onclick = attempt(() => choose(null, true))
$('cup').onclick = attempt(() => openScene())
$('build').onclick = attempt(build)
$('span').onchange = () => {
  $('start').max = Math.max(0, media.duration - +$('span').value/12)
  $('start').oninput()
}
$('shift').oninput = drawCrop
$('start').oninput = () => { media.currentTime = +$('start').value }
$('reconnect').onclick = attempt(() => openScene(null,true))
$('play').onclick = () => { session.playing = !session.playing; controls(session) }
$('time').oninput = () => { session.index = +$('time').value; session.playing = false; controls(session) }
$('anchor').onclick = () => {
  session.anchor = session.anchor ? 0 : (session.take?.[Math.floor(session.index)]?.frame ?? Math.floor(session.index)) + 1
  change()
  controls(session)
}
$('record').onclick = () => {
  const s = session
  if (s.recording) {
    s.take = s.recording.length ? s.recording : null
    s.recording = null
    s.index = 0
    s.playing = true
    if (s.take) attempt(refine)()
  } else {
    s.recording = []
    s.next = performance.now()
    change()
  }
  controls(s)
}
for (const id of ['x','y','z','turn']) $(id).oninput = change
$('reset').onclick = reset
$('run').onclick = attempt(refine)
$('auto').onchange = () => {
  clearTimeout(session.timer)
  if ($('auto').checked && !session.revision) attempt(refine)()
}
$('save').onclick = attempt(async () => {
  const s = session
  const body = JSON.stringify({version:s.meta.version, revision:s.revision})
  const url = URL.createObjectURL(await (await request('/export',body)).blob())
  const link = document.createElement('a')
  link.download = 'replay.mp4'
  link.href = url
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 10000)
})
for (const button of document.querySelectorAll('[data-view]')) {
  button.onclick = () => {
    display = button.dataset.view
    for (const b of document.querySelectorAll('[data-view]')) b.ariaPressed = String(b===button)
  }
}
canvas.onpointerdown = e => {
  if (!session) return
  canvas.setPointerCapture(e.pointerId)
  drag = [e.clientX,e.clientY,e.shiftKey && !$('object').hidden]
}
canvas.onpointermove = e => {
  if (!drag || !session) return
  const x = e.clientX-drag[0], y = e.clientY-drag[1]
  if (drag[2]) {
    $('x').value = +$('x').value + x*.002
    $('y').value = +$('y').value - y*.002
  } else {
    session.pose[3] += x*.003
    session.pose[4] += y*.003
  }
  drag = [e.clientX,e.clientY,drag[2]]
  change()
}
canvas.onlostpointercapture = () => { drag = null }
function holdPreview(id, active) {
  if (active) held.add(id)
  else if (!held.delete(id)) return
  hold.ariaPressed = String(held.size > 0)
}
function releaseInputs() {
  keys.clear()
  held.clear()
  hold.ariaPressed = 'false'
  drag = null
}
hold.onpointerdown = e => {
  if (hold.disabled || e.button !== 0 || !e.isPrimary) return
  e.preventDefault()
  hold.setPointerCapture(e.pointerId)
  holdPreview(e.pointerId, true)
}
hold.onpointerup = hold.onpointercancel = hold.onlostpointercapture = e => holdPreview(e.pointerId, false)
window.onkeydown = e => {
  if (!session || pair.open || e.altKey || e.ctrlKey || e.metaKey) return
  if (e.code === 'KeyG' || (e.target === hold && ['Space','Enter'].includes(e.code))) {
    e.preventDefault()
    if (!hold.disabled && !e.repeat) holdPreview(e.code, true)
    return
  }
  if (e.target.matches('input, select')) return
  if (e.code === 'Space') { e.preventDefault(); if (!e.repeat) $('play').click(); return }
  if (e.code.startsWith('Arrow')) e.preventDefault()
  keys.add(e.code)
}
window.onkeyup = e => {
  keys.delete(e.code)
  holdPreview(e.code, false)
}
window.onblur = releaseInputs
document.onvisibilitychange = () => { if (document.hidden) releaseInputs() }
