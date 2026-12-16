import {orderShader} from './order.js'
import {viewOf} from './view.js'

export function unpack(data, {n, selected = 0}) {
  if (data.byteLength !== 24 + n * 10) throw Error('Incomplete preview frame')
  const box = new Float32Array(data, 0, 6)
  const xyz = new Uint16Array(data, 24, 3 * n)
  const packed = new Uint8Array(data, 24 + 6 * n)
  const pos = new Float32Array(n * 4)
  const rgba = new Uint8Array(n * 4)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < 3; j++) {
      pos[4*i+j] = box[j] + xyz[3*i+j] * box[j+3] / 65535
      rgba[4*i+j] = packed[4*i+j]
    }
    pos[4*i+3] = 2 ** (packed[i*4+3] / 16 - 14)
    rgba[4*i+3] = i >= n - selected ? 128 : 64
  }
  return {n, pos, rgba}
}

export class Preview {
  constructor(canvas) {
    this.canvas = canvas
  }

  async init(capacity) {
    if (!navigator.gpu) throw Error('Open localhost in a WebGPU browser with hardware acceleration.')
    const [adapter, source] = await Promise.all([
      navigator.gpu.requestAdapter(), fetch('/webgpu.wgsl').then(r => r.text()),
    ])
    if (!adapter || adapter.info?.isFallbackAdapter) throw Error('No accelerated WebGPU adapter.')
    const d = this.device = await adapter.requestDevice()
    d.onuncapturederror = e => { this.error = e.error }
    d.lost.then(info => {
      if (info.reason !== 'destroyed') this.error = Error('Graphics connection lost. Reconnect to resume.')
    })
    this.context = this.canvas.getContext('webgpu')
    const format = navigator.gpu.getPreferredCanvasFormat()
    this.context.configure({device:d, format, alphaMode:'opaque'})
    d.pushErrorScope('validation')
    const shader = d.createShaderModule({code:source})
    const blend = {operation:'add', srcFactor:'one', dstFactor:'one-minus-src-alpha'}
    const target = {format:'rgba16float', blend:{color:blend, alpha:blend}}
    this.points = await d.createRenderPipelineAsync({
      layout:'auto', vertex:{module:shader, entryPoint:'point'},
      fragment:{module:shader, entryPoint:'colour', targets:[target]},
      primitive:{topology:'triangle-strip'},
    })
    this.screen = await d.createRenderPipelineAsync({
      layout:'auto', vertex:{module:shader, entryPoint:'fullscreen'},
      fragment:{module:shader, entryPoint:'show', targets:[{format}]},
    })
    const buffer = (size, usage=GPUBufferUsage.STORAGE) =>
      d.createBuffer({size, usage:usage | GPUBufferUsage.COPY_DST})
    const bind = (pipe, resources) => d.createBindGroup({
      layout:pipe.getBindGroupLayout(0),
      entries:resources.map(([binding, resource]) => ({binding, resource})),
    })
    const image = d.createTexture({
      size:[this.canvas.width, this.canvas.height], format:target.format,
      usage:GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    }).createView()
    this.attachments = [{view:image, loadOp:'clear', storeOp:'store', clearValue:[0,0,0,0]}]
    this.screenBind = bind(this.screen, [[4,image]])
    this.view = buffer(128, GPUBufferUsage.UNIFORM)
    this.positions = buffer(capacity * 16)
    this.colours = buffer(capacity * 4)
    this.data = new Float32Array(32)
    this.count = new Uint32Array(this.data.buffer, 112)
    const bins = this.bins = 1 << 19
    this.buckets = buffer(bins * 4)
    const resources = [this.view, this.positions, this.colours, buffer(capacity*4),
      this.buckets, buffer(capacity*4), buffer((bins/256)*4), buffer(256*4)]
    const data = slots => slots.map(i => [i,{buffer:resources[i]}])
    this.pointBind = bind(this.points, data([0,1,2,3]))
    const module = d.createShaderModule({code:orderShader})
    const steps = [
      ['histogram', 0, [0,1,2,4,5]], ['chunk', bins/256, [4,6]], ['page', bins/65536, [6,7]],
      ['root', 1, [7]], ['scatter', 0, [0,3,4,5,6,7]],
    ]
    this.rounds = await Promise.all(steps.map(async ([entryPoint, n, slots]) => {
      const pipe = await d.createComputePipelineAsync({layout:'auto', compute:{module,entryPoint}})
      return {pipe, bind:bind(pipe,data(slots)), n}
    }))
    const error = await d.popErrorScope()
    if (error) throw error
  }

  draw(item, meta, row, sample) {
    if (this.error) throw this.error
    const d = this.device, q = d.queue
    const v = viewOf(row, sample, meta)
    if (this.last !== item) {
      q.writeBuffer(this.positions, 0, item.pos)
      q.writeBuffer(this.colours, 0, item.rgba)
      this.last = item
    }
    this.data.set([...v.eye,0, ...v.axes[0],0, ...v.axes[1],0, ...v.axes[2],0,
      ...v.delta,0, ...v.lens, this.canvas.width, this.canvas.height, .5,0])
    this.count.set([item.n, this.bins, 0, 0])
    q.writeBuffer(this.view, 0, this.data)
    const encoder = d.createCommandEncoder()
    encoder.clearBuffer(this.buckets)
    const sort = encoder.beginComputePass()
    for (const step of this.rounds) {
      sort.setPipeline(step.pipe)
      sort.setBindGroup(0, step.bind)
      sort.dispatchWorkgroups(step.n || Math.ceil(item.n / 256))
    }
    sort.end()
    const splats = encoder.beginRenderPass({colorAttachments:this.attachments})
    splats.setPipeline(this.points)
    splats.setBindGroup(0, this.pointBind)
    splats.draw(4, item.n)
    splats.end()
    const screen = encoder.beginRenderPass({colorAttachments:[{
      view:this.context.getCurrentTexture().createView(), loadOp:'clear', storeOp:'store',
      clearValue:[0,0,0,1],
    }]})
    screen.setPipeline(this.screen)
    screen.setBindGroup(0, this.screenBind)
    screen.draw(3)
    screen.end()
    q.submit([encoder.finish()])
  }

  close() {
    this.context?.unconfigure()
    this.device?.destroy()
  }
}
