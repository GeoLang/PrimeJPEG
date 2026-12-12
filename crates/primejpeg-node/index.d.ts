export interface Component {
  width: number
  height: number
  precision: number
  signed: boolean
  dx: number
  dy: number
}

export interface Info {
  format: string
  width: number
  height: number
  x0: number
  y0: number
  components: Component[]
  tileWidth: number
  tileHeight: number
  tilesAcross: number
  tilesDown: number
  levels: number
  layers: number
  progression: string
  reversible: boolean
  ht: boolean
  rsiz: number
  colour: string
}

export interface Region {
  x: number
  y: number
  width: number
  height: number
}

export interface DecodeOptions {
  reduce?: number
  layers?: number
  region?: Region
  components?: number[]
  bits?: 8 | 16
  interleaved?: boolean
  colour?: boolean
  exact?: boolean
  precise?: boolean
}

export interface Image {
  width: number
  height: number
  channels: number
  bits: number
  data: Buffer | Uint16Array
}

export interface ImageLayout {
  width: number
  height: number
  components: number
  precision?: number
  signed?: boolean
  interleaved?: boolean
}

export type Order = 'LRCP' | 'RLCP' | 'RPCL' | 'PCRL' | 'CPRL'

export interface EncodeOptions {
  lossless?: boolean
  rates?: number[]
  quality?: number
  layers?: number
  levels?: number
  tiles?: [number, number]
  order?: Order
  ht?: boolean
  profile?: string
  jp2?: boolean
  threads?: number
  comment?: string
}

export function info(data: Uint8Array): Info
export function decode(data: Uint8Array, options?: DecodeOptions): Promise<Image>
export function decodeRegion(data: Uint8Array, region: Region, options?: DecodeOptions): Promise<Image>
export function encode(
  samples: Uint8Array | Uint16Array,
  layout: ImageLayout,
  options?: EncodeOptions,
): Promise<Buffer>
